"""Step 3.0 (T1-3b): Converged bert-base-uncased Generalisation (6 epochs, lr=3e-4, classifier+pooler)."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[4]
HF_HOME = ROOT / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, str(ROOT / "CW" / "COMP4153_CW1" / "Analysis" / "phase1_experiments"))
sys.path.insert(0, str(ROOT / "CW" / "COMP4153_CW1" / "Analysis" / "phase2_experiments"))
from run_t1_2_rnml_ablation import (
    ConfigurableRNMLTrainer,
    PrototypeBank,
    build_task_graph,
    build_tfidf_graph,
    make_hf_dataset,
    neighbor_errors,
    reset_seeds,
)
from run_t0_2_and_t2 import load_protocol_full

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

SECOND_BACKBONE = "bert-base-uncased"
OUT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = OUT_DIR / "t1_3_bert_converged_results.json"
SUMMARY_PATH = OUT_DIR / "t1_3_bert_converged_summary.md"

LR = 3e-4
EPOCHS = 6


def build_bert_oof_task_graph(pool, train_y: np.ndarray, tokenizer, n_classes: int):
    device = torch.device("cuda:0")
    dup_exists = pool["text_sha256"].duplicated().any()
    if dup_exists:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        folds = list(splitter.split(pool, train_y, groups=pool["text_sha256"]))
    else:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        folds = list(splitter.split(pool, train_y))

    oof_rows = []
    for f_idx, (tr_idx, te_idx) in enumerate(folds):
        reset_seeds(42)
        base = AutoModelForSequenceClassification.from_pretrained(SECOND_BACKBONE, num_labels=n_classes)
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["query", "value"], modules_to_save=["classifier", "pooler"], bias="none",
        )
        model = get_peft_model(base, lora_cfg).to(device)
        tr_ds = make_hf_dataset(pool.iloc[tr_idx], tokenizer, train_y[tr_idx])
        te_ds = make_hf_dataset(pool.iloc[te_idx], tokenizer, train_y[te_idx])
        with TemporaryDirectory(prefix="comp4153_bert_conv_oof_") as tmpdir:
            args = TrainingArguments(
                output_dir=tmpdir, num_train_epochs=EPOCHS,
                per_device_train_batch_size=16, per_device_eval_batch_size=32,
                learning_rate=LR, warmup_ratio=0.06, weight_decay=0.0,
                optim="adamw_torch", fp16=True, bf16=False, dataloader_num_workers=0,
                eval_strategy="no", save_strategy="no", logging_strategy="no",
                report_to=[], seed=42, data_seed=42,
            )
            tr = Trainer(model=model, args=args, train_dataset=tr_ds, data_collator=default_data_collator)
            tr.train()
            model.eval()
            preds = []
            loader = DataLoader(te_ds, batch_size=32, shuffle=False, collate_fn=default_data_collator)
            with torch.inference_mode():
                for batch in loader:
                    inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                    preds.extend(model(**inp).logits.argmax(dim=-1).cpu().tolist())
        for sid, t_lbl, p_lbl in zip(pool["source_id"].iloc[te_idx], train_y[te_idx], preds):
            oof_rows.append({
                "source_id": sid, "true_class_id": int(t_lbl), "predicted_class_id": int(p_lbl), "fold": f_idx
            })
        del tr, model, base
        gc.collect()
        torch.cuda.empty_cache()

    oof_acc = sum(int(r["true_class_id"] == r["predicted_class_id"]) for r in oof_rows) / len(oof_rows)
    graph, mask, digest = build_task_graph(oof_rows, n_classes, min_count=1, min_folds=1)
    stats = {"oof_acc": float(oof_acc), "edges": int(mask.sum()), "empty_rows": int((~mask.any(axis=1)).sum()), "sha256": digest}
    return graph, mask, stats


def run_bert_fit(ds: str, method: str, seed: int, pool, val, test, train_y, val_y, test_y, graphs, tokenizer, n_classes: int):
    cfgs = {
        "standard_lora": {"graph": "none", "lambda_m": 0.0, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "rnml_v1": {"graph": "tfidf", "lambda_m": 0.10, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "rnml_v2": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "attract", "proto_pool": "mean", "lambda_p": 0.01, "conf_thresh": 0.8},
    }
    cfg = cfgs[method]
    device = torch.device("cuda:0")
    reset_seeds(seed)
    base = AutoModelForSequenceClassification.from_pretrained(SECOND_BACKBONE, num_labels=n_classes)
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["query", "value"], modules_to_save=["classifier", "pooler"], bias="none",
    )
    model = get_peft_model(base, lora_cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_ds = make_hf_dataset(pool, tokenizer, train_y)
    val_ds = make_hf_dataset(val, tokenizer, val_y)
    test_ds = make_hf_dataset(test, tokenizer, test_y)

    if cfg["graph"] == "none":
        g_arr, g_mask = np.zeros((n_classes, 5), dtype=np.int64), np.zeros((n_classes, 5), dtype=bool)
    else:
        g_arr, g_mask = graphs[cfg["graph"]]
    neighbors_t = torch.tensor(g_arr, dtype=torch.long, device=device)
    mask_t = torch.tensor(g_mask, dtype=torch.bool, device=device)
    proto_bank = PrototypeBank(n_classes, model.config.hidden_size).to(device) if cfg["proto_mode"] != "none" else None
    warmup_steps = (len(pool) + 15) // 16

    with TemporaryDirectory(prefix="comp4153_bert_conv_") as tmpdir:
        args = TrainingArguments(
            output_dir=tmpdir, num_train_epochs=EPOCHS,
            per_device_train_batch_size=16, per_device_eval_batch_size=32,
            learning_rate=LR, warmup_ratio=0.06, weight_decay=0.0,
            optim="adamw_torch", fp16=True, bf16=False, dataloader_num_workers=0,
            eval_strategy="no", save_strategy="no", logging_strategy="no",
            report_to=[], seed=seed, data_seed=seed,
        )
        trainer = ConfigurableRNMLTrainer(
            model=model, args=args, train_dataset=train_ds, data_collator=default_data_collator,
            cfg=cfg, neighbors_t=neighbors_t, mask_t=mask_t, proto_bank=proto_bank, warmup_steps=warmup_steps,
        )
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        tr_out = trainer.train()
        torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t0
        train_peak = torch.cuda.max_memory_allocated(device) / 1024**2

        model.eval()
        def predict_split(ds_split):
            preds = []
            loader = DataLoader(ds_split, batch_size=32, shuffle=False, collate_fn=default_data_collator)
            with torch.inference_mode():
                for batch in loader:
                    inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                    preds.extend(model(**inp).logits.argmax(dim=-1).cpu().tolist())
            return np.asarray(preds, dtype=np.int64)

        val_pred = predict_split(val_ds)
        test_pred = predict_split(test_ds)

    cids = list(range(n_classes))
    tg, tm = graphs["task_c1"]
    t_tnbr, _ = neighbor_errors(test_y, test_pred, tg, tm)

    del trainer, model, base
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "dataset": ds,
        "backbone": SECOND_BACKBONE,
        "schedule": f"{EPOCHS}ep_lr{LR}_pooler",
        "method": method,
        "seed": seed,
        "trainable_parameters": int(trainable_params),
        "total_parameters": int(total_params),
        "optimizer_steps": int(tr_out.global_step),
        "train_seconds": float(train_sec),
        "train_peak_mib": float(train_peak),
        "val_accuracy": float(accuracy_score(val_y, val_pred)),
        "val_macro_f1": float(f1_score(val_y, val_pred, labels=cids, average="macro", zero_division=0)),
        "val_predictions": val_pred.tolist(),
        "test_accuracy": float(accuracy_score(test_y, test_pred)),
        "test_macro_f1": float(f1_score(test_y, test_pred, labels=cids, average="macro", zero_division=0)),
        "test_errors": int((test_y != test_pred).sum()),
        "test_task_nbr_errors": t_tnbr,
        "test_predictions": test_pred.tolist(),
    }


def save_json(data: dict) -> None:
    tmp = RESULTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(RESULTS_PATH)


def write_summary(data: dict, test_ys: dict) -> None:
    runs = data["runs"]
    lines = [f"# T1-3b Converged Second Backbone Summary (`{SECOND_BACKBONE}`, {EPOCHS} epochs, lr={LR}, classifier+pooler)\n"]
    lines.append("## Graph Stats\n```json\n" + json.dumps(data["graph_stats"], indent=2) + "\n```\n")
    for ds in ("banking77", "clinc150"):
        lines.append(f"\n## {ds.upper()} 3-Seed Results (`{SECOND_BACKBONE}` converged)\n")
        lines.append("| Method | Val Acc Mean±SD % | Test Acc Mean±SD % | Test F1 Mean±SD % | Test Err (3-seed) | Task-Nbr Err | Pooled ΔAcc vs LoRA (pp) | Pooled Holm p |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        ty = test_ys[ds]
        raw_p = {}
        for m in ("rnml_v1", "rnml_v2"):
            tc = sum(int(((np.asarray(runs[f"{ds}|standard_lora|{s}"]["test_predictions"]) != ty) & (np.asarray(runs[f"{ds}|{m}|{s}"]["test_predictions"]) == ty)).sum()) for s in (42, 123, 456))
            tg = sum(int(((np.asarray(runs[f"{ds}|standard_lora|{s}"]["test_predictions"]) == ty) & (np.asarray(runs[f"{ds}|{m}|{s}"]["test_predictions"]) != ty)).sum()) for s in (42, 123, 456))
            raw_p[m] = binomtest(tc, tc + tg, p=0.5).pvalue if (tc + tg) else 1.0
        ordered = sorted(raw_p, key=lambda k: raw_p[k])
        holm = {}
        rmax = 0.0
        for rank, k in enumerate(ordered):
            rmax = max(rmax, min(1.0, raw_p[k] * (len(ordered) - rank)))
            holm[k] = rmax

        for m in ("standard_lora", "rnml_v1", "rnml_v2"):
            rs = [runs[f"{ds}|{m}|{s}"] for s in (42, 123, 456)]
            va = [100 * r["val_accuracy"] for r in rs]
            ta = [100 * r["test_accuracy"] for r in rs]
            tf = [100 * r["test_macro_f1"] for r in rs]
            terr = sum(r["test_errors"] for r in rs)
            tnbr = sum(r["test_task_nbr_errors"] for r in rs)
            if m == "standard_lora":
                d_str, p_str = "0.00 (ref)", "—"
            else:
                l_accs = [100 * runs[f"{ds}|standard_lora|{s}"]["test_accuracy"] for s in (42, 123, 456)]
                d_str = f"{np.mean(ta) - np.mean(l_accs):+.2f}"
                p_str = f"{holm[m]:.4f}"
            lines.append(
                f"| {m} | {np.mean(va):.2f} ± {np.std(va, ddof=1):.2f} | "
                f"{np.mean(ta):.2f} ± {np.std(ta, ddof=1):.2f} | "
                f"{np.mean(tf):.2f} ± {np.std(tf, ddof=1):.2f} | "
                f"{terr} | {tnbr} | {d_str} | {p_str} |"
            )

    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    assert torch.cuda.is_available(), "CUDA required"
    tokenizer = AutoTokenizer.from_pretrained(SECOND_BACKBONE)
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {"runs": {}, "graph_stats": {}, "graphs_cache": {}}

    test_ys = {}
    for ds in ("banking77", "clinc150"):
        pool, val, test, lbl2id, _ = load_protocol_full(ds)
        n_classes = len(lbl2id)
        train_y = pool["label"].map(lbl2id).to_numpy(dtype=np.int64)
        val_y = val["label"].map(lbl2id).to_numpy(dtype=np.int64)
        test_y = test["label"].map(lbl2id).to_numpy(dtype=np.int64)
        test_ys[ds] = test_y

        tf_g = build_tfidf_graph(pool, train_y, n_classes)
        if ds in data.get("graphs_cache", {}):
            tc1_g = np.asarray(data["graphs_cache"][ds]["g"], dtype=np.int64)
            tc1_m = np.asarray(data["graphs_cache"][ds]["m"], dtype=bool)
        else:
            tc1_g, tc1_m, g_stats = build_bert_oof_task_graph(pool, train_y, tokenizer, n_classes)
            data["graph_stats"][ds] = g_stats
            data.setdefault("graphs_cache", {})[ds] = {"g": tc1_g.tolist(), "m": tc1_m.tolist()}
            save_json(data)
            print(f"[{ds}] BERT Converged OOF Task Graph: {g_stats}", flush=True)

        graphs = {"tfidf": (tf_g, np.ones_like(tf_g, dtype=bool)), "task_c1": (tc1_g, tc1_m)}
        for method in ("standard_lora", "rnml_v1", "rnml_v2"):
            for seed in (42, 123, 456):
                rkey = f"{ds}|{method}|{seed}"
                if rkey in data["runs"]:
                    print(f"[SKIP] {rkey}", flush=True)
                    continue
                res = run_bert_fit(ds, method, seed, pool, val, test, train_y, val_y, test_y, graphs, tokenizer, n_classes)
                data["runs"][rkey] = res
                save_json(data)
                print(
                    f"[DONE] {rkey}: Val={100*res['val_accuracy']:.2f}% Test={100*res['test_accuracy']:.2f}% "
                    f"({res['train_seconds']:.1f}s)",
                    flush=True,
                )

    write_summary(data, test_ys)
    print(f"T1-3b CONVERGED COMPLETE -> {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
