"""Step 4B (T1-1): Low-Resource Few-Shot Controlled Study (5-Shot & 10-Shot, Pool -> Validation ONLY)."""

import argparse
import gc
import json
import os
import subprocess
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

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

from run_t1_2_rnml_ablation import (
    BACKBONE,
    ConfigurableRNMLTrainer,
    PrototypeBank,
    bootstrap_ci,
    build_configs,
    build_task_graph,
    load_protocol_pool_val,
    make_hf_dataset,
    neighbor_errors,
    reset_seeds,
)

OUT_DIR = Path(__file__).resolve().parent
SPLITS_PATH = OUT_DIR / "t1_1_splits.json"
RESULTS_PATH = OUT_DIR / "t1_1_results.json"
SUMMARY_PATH = OUT_DIR / "t1_1_summary.md"

def resolve_worker_python(env_var: str, venv_name: str, root: Path = ROOT) -> Path:
    """Resolve worker interpreter: explicit env override -> legacy venv (Win/POSIX) -> sys.executable."""
    override = os.environ.get(env_var, "").strip()
    if override:
        candidate = Path(override).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(
                f"{env_var}={override!r} does not point to an existing Python executable."
            )
        return candidate

    legacy_candidates = (
        root / ".venv" / venv_name / "Scripts" / "python.exe",
        root / ".venv" / venv_name / "bin" / "python",
        root / ".venv" / venv_name / "bin" / "python3",
    )
    for candidate in legacy_candidates:
        if candidate.is_file():
            return candidate

    return Path(sys.executable)


SETFIT_PY = resolve_worker_python("SETFIT_PYTHON", "cw1_setfit")
FASTFIT_PY = resolve_worker_python("FASTFIT_PYTHON", "cw1_fastfit")

EPOCH_BUDGET = {
    ("banking77", 5): 20,
    ("banking77", 10): 15,
    ("clinc150", 5): 15,
    ("clinc150", 10): 10,
}


def build_or_load_splits(contexts):
    if SPLITS_PATH.exists():
        return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    splits = {}
    for ds, (pool, val, lbl2id, _) in contexts.items():
        val_sids = set(val["source_id"])
        for k in (5, 10):
            for seed in (42, 123, 456):
                sampled = (
                    pool.groupby("label", group_keys=False, sort=True)
                    .sample(n=k, random_state=seed)
                    .sort_values("source_id")
                )
                sids = sampled["source_id"].tolist()
                assert len(sids) == k * len(lbl2id)
                assert set(sids).isdisjoint(val_sids)
                splits[f"{ds}|{k}|{seed}"] = sids
    SPLITS_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def build_fewshot_tfidf_graph(sub_pool, y, n_classes):
    for min_df in (2, 1):
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=min_df, max_features=12000)
        mat = vec.fit_transform(sub_pool["text"].tolist())
        if mat.shape[1] >= 10:
            break
    centroids = np.vstack([np.asarray(mat[y == c].mean(axis=0)) for c in range(n_classes)])
    sims = cosine_similarity(centroids)
    np.fill_diagonal(sims, -np.inf)
    return np.argsort(-sims, axis=1)[:, :5].astype(np.int64)


def build_fewshot_oof_task_graph(sub_pool, sub_y, n_classes, epochs, tokenizer, min_count=1):
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    device = torch.device("cuda:0")
    oof_rows = []
    for fold, (fit_idx, held_idx) in enumerate(skf.split(sub_pool, sub_y)):
        reset_seeds(42)
        base = AutoModelForSequenceClassification.from_pretrained(BACKBONE, num_labels=n_classes)
        model = get_peft_model(
            base,
            LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
                       target_modules=["query", "value"], bias="none"),
        ).to(device)
        fit_ds = make_hf_dataset(sub_pool.iloc[fit_idx], tokenizer, sub_y[fit_idx])
        held_ds = make_hf_dataset(sub_pool.iloc[held_idx], tokenizer, sub_y[held_idx])
        with TemporaryDirectory(prefix="comp4153_t1_1_oof_") as tmpdir:
            args = TrainingArguments(
                output_dir=tmpdir, num_train_epochs=epochs, per_device_train_batch_size=16,
                learning_rate=2e-4, warmup_ratio=0.06, seed=42, data_seed=42, fp16=False,
                save_strategy="no", logging_strategy="no", report_to="none", disable_tqdm=True,
                remove_unused_columns=False,
            )
            trainer = Trainer(model=model, args=args, train_dataset=fit_ds, data_collator=default_data_collator)
            trainer.train()
            model.eval()
            loader = DataLoader(held_ds, batch_size=32, shuffle=False, collate_fn=default_data_collator)
            preds = []
            with torch.inference_mode():
                for batch in loader:
                    batch.pop("labels")
                    preds.extend(model(**{k: v.to(device) for k, v in batch.items()}).logits.argmax(dim=-1).cpu().tolist())
        for pos, pred_c in zip(held_idx, preds):
            oof_rows.append({
                "source_id": sub_pool.iloc[pos]["source_id"],
                "true_class_id": int(sub_y[pos]),
                "predicted_class_id": int(pred_c),
                "fold": fold,
            })
        del model, trainer
        gc.collect()
        torch.cuda.empty_cache()
    return build_task_graph(oof_rows, n_classes, min_count=min_count, min_folds=1)


def run_peft_fewshot(method, cfg, seed, epochs, sub_pool, sub_y, val, val_y, graphs, tokenizer, n_classes):
    device = torch.device("cuda:0")
    reset_seeds(seed)
    base = AutoModelForSequenceClassification.from_pretrained(BACKBONE, num_labels=n_classes)
    init_w = "pissa" if method == "pissa" else True
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["query", "value"], bias="none", init_lora_weights=init_w,
    )
    model = get_peft_model(base, lora_cfg).to(device)
    train_ds = make_hf_dataset(sub_pool, tokenizer, sub_y)
    val_ds = make_hf_dataset(val, tokenizer, val_y)

    if cfg["graph"] == "none":
        g_arr, g_mask = np.zeros((n_classes, 5), dtype=np.int64), np.zeros((n_classes, 5), dtype=bool)
    else:
        g_arr, g_mask = graphs[cfg["graph"]]

    neighbors_t = torch.tensor(g_arr, dtype=torch.long, device=device)
    mask_t = torch.tensor(g_mask, dtype=torch.bool, device=device)
    proto_bank = PrototypeBank(n_classes, model.config.hidden_size).to(device) if cfg["proto_mode"] != "none" else None
    warmup_steps = max(1, (len(sub_pool) + 15) // 16)

    with TemporaryDirectory(prefix="comp4153_t1_1_") as tmpdir:
        args = TrainingArguments(
            output_dir=tmpdir, num_train_epochs=epochs, per_device_train_batch_size=16,
            per_device_eval_batch_size=32, learning_rate=2e-4, warmup_ratio=0.06,
            seed=seed, data_seed=seed, fp16=False, save_strategy="no",
            logging_strategy="no", report_to="none", disable_tqdm=True, remove_unused_columns=False,
        )
        trainer = ConfigurableRNMLTrainer(
            model=model, args=args, train_dataset=train_ds, data_collator=default_data_collator,
            cfg=cfg, neighbors_t=neighbors_t, mask_t=mask_t, proto_bank=proto_bank, warmup_steps=warmup_steps,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        trainer.train()
        torch.cuda.synchronize()
        train_s = time.perf_counter() - t0
        train_mib = torch.cuda.max_memory_allocated() / 1024**2

        model.eval()
        loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=default_data_collator)
        preds = []
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.inference_mode():
            for batch in loader:
                batch.pop("labels")
                preds.extend(model(**{k: v.to(device) for k, v in batch.items()}).logits.argmax(dim=-1).cpu().tolist())
        torch.cuda.synchronize()
        pred_s = time.perf_counter() - t1
        pred_mib = torch.cuda.max_memory_allocated() / 1024**2

    pred_arr = np.asarray(preds, dtype=np.int64)
    acc = float(accuracy_score(val_y, pred_arr))
    f1 = float(f1_score(val_y, pred_arr, labels=list(range(n_classes)), average="macro", zero_division=0))
    del model, trainer, proto_bank
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "accuracy": acc, "macro_f1": f1, "errors": int((val_y != pred_arr).sum()),
        "train_seconds": train_s, "prediction_seconds": pred_s,
        "train_peak_mib": train_mib, "pred_peak_mib": pred_mib, "predictions": preds,
    }


def run_subprocess_worker(py_exe, worker_script, train_df, val_df, seed, n_classes, epochs=None):
    with TemporaryDirectory(prefix="comp4153_t1_1_sub_") as tmpdir:
        tmp = Path(tmpdir)
        tr_csv = tmp / "train.csv"
        va_csv = tmp / "val.csv"
        out_json = tmp / "out.json"
        train_df[["text", "class_id", "intent"]].to_csv(tr_csv, index=False)
        val_df[["text", "class_id", "intent"]].to_csv(va_csv, index=False)
        cmd = [str(py_exe), str(OUT_DIR / worker_script),
               "--train-csv", str(tr_csv), "--val-csv", str(va_csv),
               "--seed", str(seed), "--n-classes", str(n_classes), "--out-json", str(out_json)]
        if epochs is not None:
            cmd.extend(["--epochs", str(epochs)])
        subprocess.run(cmd, check=True)
        return json.loads(out_json.read_text(encoding="utf-8"))


def save_results(data):
    tmp = RESULTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(RESULTS_PATH)


def write_summary(data, contexts):
    runs = data["runs"]
    lines = ["# T1-1 Few-Shot Controlled Study Summary (5-Shot & 10-Shot, Pool -> Validation Only)\n"]
    methods = sorted({r["method"] for r in runs.values()})
    for ds in ("banking77", "clinc150"):
        _, val, _, id2int = contexts[ds]
        val_y = val["class_id"].to_numpy(dtype=np.int64)
        n_cls = len(id2int)
        for k in (5, 10):
            lines.append(f"\n## {ds.upper()} {k}-Shot (3 Seeds: 42 / 123 / 456)\n")
            lines.append("| Method | Acc Mean ± SD % | F1 Mean ± SD % | ΔAcc vs LoRA (pp) | Min McNemar p (3 seeds) | Train s (mean) | Peak MiB |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for m in methods:
                sd_runs = [runs.get(f"{ds}|{k}|{m}|{s}") for s in (42, 123, 456)]
                if any(r is None for r in sd_runs):
                    continue
                accs = [100 * r["accuracy"] for r in sd_runs]
                f1s = [100 * r["macro_f1"] for r in sd_runs]
                t_mean = np.mean([r["train_seconds"] for r in sd_runs])
                v_max = max(r["train_peak_mib"] for r in sd_runs)
                if m == "lora":
                    delta_str, p_str = "0.00 (ref)", "—"
                else:
                    lora_runs = [runs[f"{ds}|{k}|lora|{s}"] for s in (42, 123, 456)]
                    deltas = [100 * (r["accuracy"] - lr["accuracy"]) for r, lr in zip(sd_runs, lora_runs)]
                    pvals = []
                    for r, lr in zip(sd_runs, lora_runs):
                        c_arr, l_arr = np.asarray(r["predictions"]), np.asarray(lr["predictions"])
                        corr = int(((l_arr != val_y) & (c_arr == val_y)).sum())
                        reg = int(((l_arr == val_y) & (c_arr != val_y)).sum())
                        pvals.append(binomtest(corr, corr + reg, p=0.5).pvalue if corr + reg else 1.0)
                    delta_str = f"{np.mean(deltas):+.2f}"
                    p_str = f"{min(pvals):.4f}"
                lines.append(f"| {m} | {np.mean(accs):.2f} ± {np.std(accs, ddof=1):.2f} | "
                             f"{np.mean(f1s):.2f} ± {np.std(f1s, ddof=1):.2f} | {delta_str} | {p_str} | {t_mean:.1f} | {v_max:.1f} |")
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repaired-cfg", type=str, default=None, help="Optional JSON string or T1-2 config name")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)

    contexts = {}
    from datasets import load_dataset as _hf_load_ds
    b77_names = _hf_load_ds("PolyAI/banking77")["train"].features["label"].names
    for ds in ("banking77", "clinc150"):
        pool, val, lbl2id = load_protocol_pool_val(ds)
        if ds == "banking77":
            id2int = {i: b77_names[int(l)] for l, i in lbl2id.items()}
        else:
            id2int = {i: str(l) for l, i in lbl2id.items()}
        pool = pool.copy()
        val = val.copy()
        pool["class_id"] = pool["label"].map(lbl2id).astype(int)
        val["class_id"] = val["label"].map(lbl2id).astype(int)
        pool["intent"] = pool["class_id"].map(id2int)
        val["intent"] = val["class_id"].map(id2int)
        contexts[ds] = (pool, val, lbl2id, id2int)

    splits = build_or_load_splits(contexts)
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {"runs": {}}

    peft_cfgs = {
        "lora": {"graph": "none", "lambda_m": 0.0, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "pissa": {"graph": "none", "lambda_m": 0.0, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "rnml_v1": {"graph": "tfidf", "lambda_m": 0.10, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "rnml_v2": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "attract", "proto_pool": "mean", "lambda_p": 0.01, "conf_thresh": 0.8},
    }
    if args.repaired_cfg:
        all_t12 = build_configs()
        if args.repaired_cfg in all_t12:
            peft_cfgs["rnml_v2_repaired"] = all_t12[args.repaired_cfg]
        else:
            peft_cfgs["rnml_v2_repaired"] = json.loads(args.repaired_cfg)

    for ds in ("banking77", "clinc150"):
        pool, val, lbl2id, id2int = contexts[ds]
        n_classes = len(lbl2id)
        val_y = val["class_id"].to_numpy(dtype=np.int64)
        pool_by_id = pool.set_index("source_id", drop=False)

        for k in (5, 10):
            epochs = EPOCH_BUDGET[(ds, k)]
            for seed in (42, 123, 456):
                sids = splits[f"{ds}|{k}|{seed}"]
                sub_pool = pool_by_id.loc[sids].reset_index(drop=True)
                sub_y = sub_pool["class_id"].to_numpy(dtype=np.int64)

                # Subprocess baselines: SetFit & FastFit
                for m_name, py_exe, script, ep in (
                    ("setfit", SETFIT_PY, "run_t1_1_setfit_worker.py", None),
                    ("fastfit", FASTFIT_PY, "run_t1_1_fastfit_worker.py", epochs),
                ):
                    rkey = f"{ds}|{k}|{m_name}|{seed}"
                    if rkey not in data["runs"]:
                        res = run_subprocess_worker(py_exe, script, sub_pool, val, seed, n_classes, ep)
                        res.update(dataset=ds, k=k, method=m_name, seed=seed, epochs=ep)
                        data["runs"][rkey] = res
                        save_results(data)
                        print(f"[{ds} {k}-shot] {m_name} s={seed}: Acc={100*res['accuracy']:.2f}% F1={100*res['macro_f1']:.2f}% ({res['train_seconds']:.1f}s)", flush=True)

                # Build split-local graphs only if any PEFT graph job is pending
                pending_peft = [m for m in peft_cfgs if f"{ds}|{k}|{m}|{seed}" not in data["runs"]]
                if not pending_peft:
                    continue
                tf_g = build_fewshot_tfidf_graph(sub_pool, sub_y, n_classes)
                graphs = {"tfidf": (tf_g, np.ones_like(tf_g, dtype=bool))}
                if any(peft_cfgs[m]["graph"].startswith("task") for m in pending_peft):
                    tc1_g, tc1_m, _ = build_fewshot_oof_task_graph(sub_pool, sub_y, n_classes, epochs, tokenizer, min_count=1)
                    graphs["task_c1"] = (tc1_g, tc1_m)
                    if any(peft_cfgs[m]["graph"] == "task_c2" for m in pending_peft):
                        # Re-use same OOF if needed via count>=2
                        tc2_g, tc2_m, _ = build_fewshot_oof_task_graph(sub_pool, sub_y, n_classes, epochs, tokenizer, min_count=2)
                        graphs["task_c2"] = (tc2_g, tc2_m)

                for m_name in pending_peft:
                    rkey = f"{ds}|{k}|{m_name}|{seed}"
                    res = run_peft_fewshot(m_name, peft_cfgs[m_name], seed, epochs, sub_pool, sub_y, val, val_y, graphs, tokenizer, n_classes)
                    res.update(dataset=ds, k=k, method=m_name, seed=seed, epochs=epochs)
                    data["runs"][rkey] = res
                    save_results(data)
                    print(f"[{ds} {k}-shot] {m_name} s={seed}: Acc={100*res['accuracy']:.2f}% F1={100*res['macro_f1']:.2f}% ({res['train_seconds']:.1f}s)", flush=True)

    write_summary(data, contexts)
    print(f"T1-1 COMPLETE. Summary written to {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
