"""Step 2.3 (T0-2 + T2-1 + T2-2): PiSSA 3-seed, Full-FT RoBERTa 3-seed, Calibration/OOS, & Trained Geometry."""

from __future__ import annotations

import argparse
import gc
import hashlib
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
from run_t1_2_rnml_ablation import (
    BACKBONE,
    CLINC_LOCAL,
    CLINC_SHA256,
    ConfigurableRNMLTrainer,
    PrototypeBank,
    build_task_graph,
    build_tfidf_graph,
    make_hf_dataset,
    normalize_text,
    pool_repr,
    reset_seeds,
    text_hash,
)

import nbformat

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

OUT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = OUT_DIR / "t0_2_t2_results.json"
SUMMARY_PATH = OUT_DIR / "t0_2_t2_summary.md"


def load_protocol_full(dataset_name: str):
    if dataset_name == "banking77":
        raw = load_dataset("PolyAI/banking77")
        train = raw["train"].to_pandas().copy()
        test = raw["test"].to_pandas().copy()
        train["source_id"] = [f"banking77_train_{i}" for i in range(len(train))]
        test["source_id"] = [f"banking77_test_{i}" for i in range(len(test))]
        train["text_sha256"] = train["text"].map(text_hash)
        test["text_sha256"] = test["text"].map(text_hash)
        cleaned = train.loc[~train["text_sha256"].isin(set(test["text_sha256"]))].copy()
        pool, val = train_test_split(cleaned, test_size=0.10, random_state=42, stratify=cleaned["label"])
        pool, val = pool.reset_index(drop=True), val.reset_index(drop=True)
        labels = sorted(pool["label"].unique().tolist())
        lbl2id = {l: i for i, l in enumerate(labels)}
        return pool, val, test.reset_index(drop=True), lbl2id, None

    raw_bytes = CLINC_LOCAL.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == CLINC_SHA256
    data = json.loads(raw_bytes)

    def make_split(key: str, prefix: str, include_oos: bool = False):
        rows = [(t, l, i) for i, (t, l) in enumerate(data[key]) if include_oos or l != "oos"]
        df = pd.DataFrame({
            "text": [t for t, _, _ in rows],
            "label": [l for _, l, _ in rows],
            "source_id": [f"{prefix}_{i}" for _, _, i in rows],
        })
        df["text_sha256"] = df["text"].map(text_hash)
        return df

    train = make_split("train", "clinc_train")
    val = make_split("val", "clinc_validation")
    test = make_split("test", "clinc_test")
    oos_test = make_split("oos_test", "clinc_oos_test", include_oos=True)
    drop = set(val["text_sha256"]) | set(test["text_sha256"])
    pool = train.loc[~train["text_sha256"].isin(drop)].copy().reset_index(drop=True)
    labels = sorted(pool["label"].unique().tolist())
    lbl2id = {l: i for i, l in enumerate(labels)}
    return pool, val.reset_index(drop=True), test.reset_index(drop=True), lbl2id, oos_test.reset_index(drop=True)


@torch.inference_mode()
def infer_logits_and_reps(model, ds, device, need_reps: bool = False):
    model.eval()
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=default_data_collator)
    all_logits = []
    all_cls, all_mean = [], []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for batch in loader:
        attn = batch["attention_mask"].to(device)
        inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        out = model(**inp, output_hidden_states=need_reps)
        all_logits.append(out.logits.detach().cpu().float())
        if need_reps:
            h = out.hidden_states[-1]
            all_cls.append(pool_repr(h, attn, "cls").detach().cpu().float())
            all_mean.append(pool_repr(h, attn, "mean").detach().cpu().float())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
    logits = torch.cat(all_logits, dim=0).numpy()
    cls_emb = torch.cat(all_cls, dim=0).numpy() if need_reps else None
    mean_emb = torch.cat(all_mean, dim=0).numpy() if need_reps else None
    return logits, cls_emb, mean_emb, elapsed, peak


def compute_calibration_metrics(logits: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    logits_t = torch.from_numpy(logits).float()
    probs = torch.softmax(logits_t, dim=-1).numpy()
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    nll = float(F.cross_entropy(logits_t, torch.from_numpy(y).long()).item())
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b1 == 1.0:
            m = (conf >= b0) & (conf <= b1)
        else:
            m = (conf >= b0) & (conf < b1)
        if m.any():
            ece += (m.sum() / len(conf)) * abs(acc[m].mean() - conf[m].mean())
    return {
        "ece_15bin": float(ece),
        "nll": nll,
        "mean_conf": float(conf.mean()),
        "mean_conf_correct": float(conf[acc == 1].mean()) if (acc == 1).any() else None,
        "mean_conf_error": float(conf[acc == 0].mean()) if (acc == 0).any() else None,
    }


def compute_oos_metrics(id_logits: np.ndarray, oos_logits: np.ndarray) -> dict:
    def score_stats(id_scores: np.ndarray, oos_scores: np.ndarray) -> dict:
        # Higher score = more in-distribution
        y_true = np.concatenate([np.ones(len(id_scores)), np.zeros(len(oos_scores))])
        scores = np.concatenate([id_scores, oos_scores])
        auroc = float(roc_auc_score(y_true, scores))
        # FPR at 95% TPR (ID recall = 0.95)
        thr = np.quantile(id_scores, 0.05)
        fpr95 = float((oos_scores >= thr).mean())
        return {"auroc": auroc, "fpr95": fpr95}

    id_probs = torch.softmax(torch.from_numpy(id_logits).float(), dim=-1).numpy()
    oos_probs = torch.softmax(torch.from_numpy(oos_logits).float(), dim=-1).numpy()
    id_msp, oos_msp = id_probs.max(axis=1), oos_probs.max(axis=1)
    id_ml, oos_ml = id_logits.max(axis=1), oos_logits.max(axis=1)
    id_eng = torch.logsumexp(torch.from_numpy(id_logits).float(), dim=-1).numpy()
    oos_eng = torch.logsumexp(torch.from_numpy(oos_logits).float(), dim=-1).numpy()
    return {
        "msp": score_stats(id_msp, oos_msp),
        "max_logit": score_stats(id_ml, oos_ml),
        "energy": score_stats(id_eng, oos_eng),
    }


def compute_geometry_metrics(pool_emb: np.ndarray, pool_y: np.ndarray,
                             test_emb: np.ndarray, test_y: np.ndarray,
                             task_graph: np.ndarray, task_mask: np.ndarray, n_classes: int) -> dict:
    # Normalize Pool centroids on L2 unit sphere
    cents = []
    for c in range(n_classes):
        mu = pool_emb[pool_y == c].mean(axis=0)
        mu = mu / max(np.linalg.norm(mu), 1e-12)
        cents.append(mu)
    cents = np.stack(cents, axis=0)  # [C, D]

    cos_mat = test_emb @ cents.T  # [N, C]
    own_cos = cos_mat[np.arange(len(test_y)), test_y]
    within_disp = float((1.0 - own_cos).mean())
    own_hit = float((cos_mat.argmax(axis=1) == test_y).mean())

    # Anisotropy: mean off-diagonal pairwise cosine on up to 1,500 random test rows
    rng = np.random.default_rng(42)
    idx = rng.choice(len(test_emb), size=min(1500, len(test_emb)), replace=False)
    sub = test_emb[idx]
    gram = sub @ sub.T
    off_mask = ~np.eye(len(sub), dtype=bool)
    anisotropy = float(gram[off_mask].mean())

    # Local centroid margin vs top Task-Graph neighbor & vs closest non-neighbor
    nbr_margins = []
    all_c_cos = cents @ cents.T
    centroid_nbr_margins = []
    for c in range(n_classes):
        if task_mask[c, 0]:
            nbr = int(task_graph[c, 0])
            centroid_nbr_margins.append(float(1.0 - all_c_cos[c, nbr]))
    for i in range(len(test_y)):
        y = int(test_y[i])
        valid_nbrs = task_graph[y][task_mask[y]]
        if len(valid_nbrs) > 0:
            max_nbr_cos = float(cos_mat[i, valid_nbrs].max())
            nbr_margins.append(float(own_cos[i] - max_nbr_cos))

    return {
        "within_class_dispersion": within_disp,
        "centroid_own_hit_acc": own_hit,
        "mean_pairwise_cos_anisotropy": anisotropy,
        "mean_test_task_nbr_cos_margin": float(np.mean(nbr_margins)) if nbr_margins else None,
        "mean_centroid_top_nbr_cos_dist": float(np.mean(centroid_nbr_margins)) if centroid_nbr_margins else None,
    }


def run_fit(dataset_name: str, method_key: str, seed: int, collect_t2: bool,
            pool, val, test, oos_test, train_y, val_y, test_y, graphs, tokenizer, n_classes: int,
            peft_fp16: bool = True):
    device = torch.device("cuda:0")
    reset_seeds(seed)
    base = AutoModelForSequenceClassification.from_pretrained(BACKBONE, num_labels=n_classes)

    train_ds = make_hf_dataset(pool, tokenizer, train_y)
    val_ds = make_hf_dataset(val, tokenizer, val_y)
    test_ds = make_hf_dataset(test, tokenizer, test_y)
    oos_ds = make_hf_dataset(oos_test, tokenizer, np.zeros(len(oos_test), dtype=np.int64)) if oos_test is not None else None

    if method_key == "full_ft":
        model = base.to(device)
        lr, wr, wd, fp16_flag = 2e-5, 0.10, 0.01, True
    elif method_key == "pissa":
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["query", "value"], modules_to_save=["classifier"],
            bias="none", init_lora_weights="pissa",
        )
        model = get_peft_model(base, lora_cfg).to(device)
        lr, wr, wd, fp16_flag = 2e-4, 0.06, 0.0, peft_fp16
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["query", "value"], bias="none",
        )
        model = get_peft_model(base, lora_cfg).to(device)
        # Frozen t0_2_t2_results.json runs executed with fp16=True (84-89 s B77 / 144-175 s C150, ~1530-1593 MiB);
        # pass --no-fp16 only if explicitly matching FP32 notebook runs.
        lr, wr, wd, fp16_flag = 2e-4, 0.06, 0.0, peft_fp16

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    with TemporaryDirectory(prefix="comp4153_p2_") as tmpdir:
        args = TrainingArguments(
            output_dir=tmpdir, num_train_epochs=3,
            per_device_train_batch_size=16, per_device_eval_batch_size=32,
            learning_rate=lr, warmup_ratio=wr, weight_decay=wd,
            optim="adamw_torch", fp16=fp16_flag, bf16=False, dataloader_num_workers=0,
            eval_strategy="no", save_strategy="no", logging_strategy="no",
            report_to=[], seed=seed, data_seed=seed,
        )
        if method_key in ("standard_lora", "rnml_v1", "rnml_v2"):
            cfgs = {
                "standard_lora": {"graph": "none", "lambda_m": 0.0, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
                "rnml_v1": {"graph": "tfidf", "lambda_m": 0.10, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
                "rnml_v2": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "attract", "proto_pool": "mean", "lambda_p": 0.01, "conf_thresh": 0.8},
            }
            cfg = cfgs[method_key]
            if cfg["graph"] == "none":
                g_arr, g_mask = np.zeros((n_classes, 5), dtype=np.int64), np.zeros((n_classes, 5), dtype=bool)
            else:
                g_arr, g_mask = graphs[cfg["graph"]]
            neighbors_t = torch.tensor(g_arr, dtype=torch.long, device=device)
            mask_t = torch.tensor(g_mask, dtype=torch.bool, device=device)
            proto_bank = PrototypeBank(n_classes, model.config.hidden_size).to(device) if cfg["proto_mode"] != "none" else None
            warmup_steps = (len(pool) + 15) // 16
            trainer = ConfigurableRNMLTrainer(
                model=model, args=args, train_dataset=train_ds, data_collator=default_data_collator,
                cfg=cfg, neighbors_t=neighbors_t, mask_t=mask_t, proto_bank=proto_bank, warmup_steps=warmup_steps,
            )
        else:
            trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=default_data_collator)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        tr_out = trainer.train()
        torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t0
        train_peak = torch.cuda.max_memory_allocated(device) / 1024**2

        val_logits, _, _, val_sec, _ = infer_logits_and_reps(model, val_ds, device, need_reps=False)
        test_logits, test_cls, test_mean, test_sec, test_peak = infer_logits_and_reps(
            model, test_ds, device, need_reps=collect_t2
        )

        val_pred = val_logits.argmax(axis=1)
        test_pred = test_logits.argmax(axis=1)
        cids = list(range(n_classes))

        res = {
            "dataset": dataset_name,
            "method": method_key,
            "seed": seed,
            "trainable_parameters": int(trainable_params),
            "total_parameters": int(total_params),
            "optimizer_steps": int(tr_out.global_step),
            "train_seconds": float(train_sec),
            "train_peak_mib": float(train_peak),
            "val_accuracy": float(accuracy_score(val_y, val_pred)),
            "val_macro_f1": float(f1_score(val_y, val_pred, labels=cids, average="macro", zero_division=0)),
            "val_errors": int((val_y != val_pred).sum()),
            "val_predictions": val_pred.tolist(),
            "test_accuracy": float(accuracy_score(test_y, test_pred)),
            "test_macro_f1": float(f1_score(test_y, test_pred, labels=cids, average="macro", zero_division=0)),
            "test_errors": int((test_y != test_pred).sum()),
            "test_predictions": test_pred.tolist(),
            "test_pred_seconds": float(test_sec),
            "test_pred_peak_mib": float(test_peak),
            "t2_calibration_val": compute_calibration_metrics(val_logits, val_y),
            "t2_calibration_test": compute_calibration_metrics(test_logits, test_y),
        }

        if collect_t2:
            if oos_ds is not None:
                oos_logits, _, _, _, _ = infer_logits_and_reps(model, oos_ds, device, need_reps=False)
                res["t2_oos"] = compute_oos_metrics(test_logits, oos_logits)
            _, pool_cls, pool_mean, _, _ = infer_logits_and_reps(model, train_ds, device, need_reps=True)
            tc1_g, tc1_m = graphs["task_c1"]
            res["t2_geometry"] = {
                "cls": compute_geometry_metrics(pool_cls, train_y, test_cls, test_y, tc1_g, tc1_m, n_classes),
                "mean": compute_geometry_metrics(pool_mean, train_y, test_mean, test_y, tc1_g, tc1_m, n_classes),
            }

    del trainer, model, base
    gc.collect()
    torch.cuda.empty_cache()
    return res


def save_json(data: dict) -> None:
    tmp = RESULTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(RESULTS_PATH)


def write_summary(data: dict) -> None:
    runs = data["runs"]
    lines = ["# T0-2 + T2-1 + T2-2 Summary (Validation & One-Shot Official Test)\n"]
    lines.append("## 1. T0-2 Three-Seed Summary (`pissa` Extra Seeds + `full_ft` RoBERTa-base)\n")
    lines.append("| Dataset | Method | Seeds | Val Acc Mean±SD % | Test Acc Mean±SD % | Test F1 Mean±SD % | Train s (mean) | Params |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for ds in ("banking77", "clinc150"):
        for method, seeds in (("pissa", [42, 123, 456]), ("full_ft", [42, 123, 456])):
            rs = [runs.get(f"{ds}|{method}|{s}") for s in seeds]
            if any(r is None for r in rs):
                continue
            va = [100 * r["val_accuracy"] for r in rs]
            ta = [100 * r["test_accuracy"] for r in rs]
            tf = [100 * r["test_macro_f1"] for r in rs]
            ts = np.mean([r["train_seconds"] for r in rs])
            tp = rs[0]["trainable_parameters"]
            lines.append(
                f"| {ds.upper()} | {method} | {','.join(map(str, seeds))} | "
                f"{np.mean(va):.2f} ± {np.std(va, ddof=1):.2f} | "
                f"{np.mean(ta):.2f} ± {np.std(ta, ddof=1):.2f} | "
                f"{np.mean(tf):.2f} ± {np.std(tf, ddof=1):.2f} | {ts:.1f} | {tp:,} |"
            )

    lines.append("\n## 2. T2-1 Calibration & CLINC150 OOS (Seed 42, Official Test)\n")
    lines.append("| Dataset | Method | Test ECE (15-bin) | Test NLL | Conf(Err) | OOS AUROC (MSP) | OOS FPR95 (MSP) | OOS AUROC (Energy) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for ds in ("banking77", "clinc150"):
        for method in ("full_ft", "pissa", "standard_lora", "rnml_v1", "rnml_v2"):
            r = runs.get(f"{ds}|{method}|42")
            if not r:
                continue
            cal = r["t2_calibration_test"]
            oos = r.get("t2_oos", {})
            msp = oos.get("msp", {})
            eng = oos.get("energy", {})
            lines.append(
                f"| {ds.upper()} | {method} | {cal['ece_15bin']:.4f} | {cal['nll']:.4f} | "
                f"{cal.get('mean_conf_error') or 0:.4f} | "
                f"{msp.get('auroc', float('nan')):.4f} | {msp.get('fpr95', float('nan')):.4f} | "
                f"{eng.get('auroc', float('nan')):.4f} |"
            )

    lines.append("\n## 3. T2-2 Trained-State Representation Geometry (Seed 42, Official Test)\n")
    lines.append("| Dataset | Method | Pooling | Within-Class Disp | Centroid Own-Hit % | Anisotropy | Task-Nbr Cos Margin |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for ds in ("banking77", "clinc150"):
        for method in ("full_ft", "pissa", "standard_lora", "rnml_v1", "rnml_v2"):
            r = runs.get(f"{ds}|{method}|42")
            if not r or "t2_geometry" not in r:
                continue
            for pmode in ("cls", "mean"):
                g = r["t2_geometry"][pmode]
                lines.append(
                    f"| {ds.upper()} | {method} | {pmode} | {g['within_class_dispersion']:.4f} | "
                    f"{100*g['centroid_own_hit_acc']:.2f} | {g['mean_pairwise_cos_anisotropy']:.4f} | "
                    f"{g.get('mean_test_task_nbr_cos_margin') or 0:.4f} |"
                )

    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_reproduced_oof(dataset_name: str, pool, train_y: np.ndarray):
    nb_name = "11_RNML_banking77.ipynb" if dataset_name == "banking77" else "12_RNML_clinc150.ipynb"
    nb = nbformat.read(str(ROOT / "CW" / "COMP4153_CW1" / "notebooks" / nb_name), as_version=4)
    repro_rows, hist_rows = {}, {}
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            pl = out.get("data", {}).get("application/json")
            if isinstance(pl, dict) and pl.get("schema") == "rnml.pool_lora_oof.v1":
                origin = out.get("metadata", {}).get("rnml_origin", "historical")
                target = repro_rows if origin == "reproduced" else hist_rows
                for r in pl["held_rows"]:
                    r_copy = dict(r)
                    r_copy["fold"] = pl["fold"]
                    target[r["source_id"]] = r_copy
    chosen = repro_rows if len(repro_rows) == len(pool) else hist_rows
    assert len(chosen) == len(pool), f"OOF count {len(chosen)} != Pool {len(pool)}"
    pool_map = dict(zip(pool["source_id"], train_y))
    for sid, r in chosen.items():
        assert pool_map[sid] == r["true_class_id"]
    return list(chosen.values())


def main():
    parser = argparse.ArgumentParser(description="T0-2 + T2-1 + T2-2 runner (frozen artifact matched FP16).")
    parser.add_argument("--fp16", dest="peft_fp16", action="store_true", default=True,
                        help="Run PEFT models in FP16 to reproduce frozen t0_2_t2_results.json (default).")
    parser.add_argument("--no-fp16", dest="peft_fp16", action="store_false",
                        help="Run PEFT models in FP32.")
    cli_args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {"runs": {}}

    # Job list: T0-2 (pissa s42,123,456; full_ft s42,123,456) + T2 Seed 42 (standard_lora, rnml_v1, rnml_v2)
    plan = [
        ("full_ft", 42, True),
        ("full_ft", 123, False),
        ("full_ft", 456, False),
        ("pissa", 42, True),
        ("pissa", 123, False),
        ("pissa", 456, False),
        ("standard_lora", 42, True),
        ("rnml_v1", 42, True),
        ("rnml_v2", 42, True),
    ]

    for ds in ("banking77", "clinc150"):
        pool, val, test, lbl2id, oos_test = load_protocol_full(ds)
        n_classes = len(lbl2id)
        train_y = pool["label"].map(lbl2id).to_numpy(dtype=np.int64)
        val_y = val["label"].map(lbl2id).to_numpy(dtype=np.int64)
        test_y = test["label"].map(lbl2id).to_numpy(dtype=np.int64)

        tf_g = build_tfidf_graph(pool, train_y, n_classes)
        oof_rows = load_reproduced_oof(ds, pool, train_y)
        tc1_g, tc1_m, _ = build_task_graph(oof_rows, n_classes, min_count=1, min_folds=1)
        graphs = {
            "tfidf": (tf_g, np.ones_like(tf_g, dtype=bool)),
            "task_c1": (tc1_g, tc1_m),
        }

        for method_key, seed, collect_t2 in plan:
            rkey = f"{ds}|{method_key}|{seed}"
            if rkey in data["runs"]:
                print(f"[SKIP] {rkey}", flush=True)
                continue
            print(f"[RUN] {rkey} (collect_t2={collect_t2})", flush=True)
            res = run_fit(
                ds, method_key, seed, collect_t2,
                pool, val, test, oos_test, train_y, val_y, test_y, graphs, tokenizer, n_classes,
                peft_fp16=cli_args.peft_fp16,
            )
            data["runs"][rkey] = res
            save_json(data)
            print(
                f"[DONE] {rkey}: Val={100*res['val_accuracy']:.2f}% Test={100*res['test_accuracy']:.2f}% "
                f"F1={100*res['test_macro_f1']:.2f}% ({res['train_seconds']:.1f}s)",
                flush=True,
            )

    write_summary(data)
    print(f"T0-2 + T2 COMPLETE -> {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
