"""Step 4A (T1-2): RNML v2 Mechanism Fix & Sensitivity Ablation (Full Pool -> Validation ONLY)."""

import argparse
import gc
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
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

import nbformat
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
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
NB_DIR = ROOT / "CW" / "COMP4153_CW1" / "notebooks"
RESULTS_PATH = OUT_DIR / "t1_2_results.json"
SUMMARY_PATH = OUT_DIR / "t1_2_summary.md"
CLINC_LOCAL = ROOT / "CW" / "COMP4153_CW1" / "data" / "clinc150" / "data_full.json"
CLINC_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"

BACKBONE = "roberta-base"
RANK_MARGINS = (1.0, 0.85, 0.70, 0.55, 0.40)
EXPECTED_TASK_STATS = {
    "banking77": {"edges": 329, "empty_rows": 1, "oof_correct": 7849},
    "clinc150": {"edges": 390, "empty_rows": 16, "oof_correct": 14273},
}


def normalize_text(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def text_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def reset_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_protocol_pool_val(dataset_name):
    if dataset_name == "banking77":
        raw = load_dataset("PolyAI/banking77")
        train = raw["train"].to_pandas().copy()
        test = raw["test"].to_pandas().copy()
        train["source_id"] = [f"banking77_train_{i}" for i in range(len(train))]
        train["text_sha256"] = train["text"].map(text_hash)
        test["text_sha256"] = test["text"].map(text_hash)
        cleaned = train.loc[~train["text_sha256"].isin(set(test["text_sha256"]))].copy()
        pool, val = train_test_split(cleaned, test_size=0.10, random_state=42, stratify=cleaned["label"])
        pool, val = pool.reset_index(drop=True), val.reset_index(drop=True)
        labels = sorted(pool["label"].unique().tolist())
        lbl2id = {l: i for i, l in enumerate(labels)}
        return pool, val, lbl2id

    raw_bytes = CLINC_LOCAL.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == CLINC_SHA256
    data = json.loads(raw_bytes)
    def make_split(key, prefix):
        rows = [(t, l, i) for i, (t, l) in enumerate(data[key]) if l != "oos"]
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
    drop = set(val["text_sha256"]) | set(test["text_sha256"])
    pool = train.loc[~train["text_sha256"].isin(drop)].copy().reset_index(drop=True)
    labels = sorted(pool["label"].unique().tolist())
    lbl2id = {l: i for i, l in enumerate(labels)}
    return pool, val.reset_index(drop=True), lbl2id


def build_tfidf_graph(pool, y, n_classes):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=12000)
    mat = vec.fit_transform(pool["text"].tolist())
    centroids = np.vstack([np.asarray(mat[y == c].mean(axis=0)) for c in range(n_classes)])
    sims = cosine_similarity(centroids)
    np.fill_diagonal(sims, -np.inf)
    graph = np.argsort(-sims, axis=1)[:, :5].astype(np.int64)
    return graph


def load_frozen_oof(dataset_name, pool, y):
    nb_name = "11_RNML_banking77.ipynb" if dataset_name == "banking77" else "12_RNML_clinc150.ipynb"
    nb = nbformat.read(str(NB_DIR / nb_name), as_version=4)
    oof_rows = []
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            pl = out.get("data", {}).get("application/json")
            if isinstance(pl, dict) and pl.get("schema") == "rnml.pool_lora_oof.v1":
                for r in pl["held_rows"]:
                    r_copy = dict(r)
                    r_copy["fold"] = pl["fold"]
                    oof_rows.append(r_copy)
    # Deduplicate across possible multiple historical emissions
    by_sid = {}
    for r in oof_rows:
        sid = r["source_id"]
        if sid in by_sid:
            assert by_sid[sid]["predicted_class_id"] == r["predicted_class_id"]
        else:
            by_sid[sid] = r
    assert len(by_sid) == len(pool), f"OOF count {len(by_sid)} != Pool {len(pool)}"
    pool_map = dict(zip(pool["source_id"], y))
    for sid, r in by_sid.items():
        assert pool_map[sid] == r["true_class_id"]
    return list(by_sid.values())


def build_task_graph(oof_rows, n_classes, min_count=1, min_folds=1):
    counts = np.zeros((n_classes, n_classes), dtype=np.int64)
    fold_sets = [[set() for _ in range(n_classes)] for _ in range(n_classes)]
    support = np.zeros(n_classes, dtype=np.int64)
    for r in oof_rows:
        t, p, f = int(r["true_class_id"]), int(r["predicted_class_id"]), int(r["fold"])
        support[t] += 1
        if t != p:
            counts[t, p] += 1
            fold_sets[t][p].add(f)

    graph = np.full((n_classes, 5), -1, dtype=np.int64)
    mask = np.zeros((n_classes, 5), dtype=bool)
    for t in range(n_classes):
        cands = []
        for p in range(n_classes):
            if p == t:
                continue
            cnt = int(counts[t, p])
            nf = len(fold_sets[t][p])
            if cnt >= min_count and nf >= min_folds:
                rate = cnt / support[t]
                cands.append((-rate, -cnt, p))
        cands.sort()
        for slot, (_, _, p) in enumerate(cands[:5]):
            graph[t, slot] = p
            mask[t, slot] = True
    digest = hashlib.sha256(
        json.dumps({"neighbor_indices": graph.tolist(), "neighbor_mask": mask.tolist()}, separators=(",", ":")).encode()
    ).hexdigest()
    return graph, mask, digest


def pool_repr(hidden_states, attention_mask, mode):
    if mode == "cls":
        rep = hidden_states[:, 0, :]
    elif mode == "mean":
        m = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        rep = (hidden_states * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
    else:
        raise ValueError(f"Unknown pooling mode: {mode}")
    return F.normalize(rep, p=2, dim=-1)


class PrototypeBank(nn.Module):
    def __init__(self, n_classes, hidden_size):
        super().__init__()
        self.register_buffer("centers", torch.zeros(n_classes, hidden_size))
        self.register_buffer("initialized", torch.zeros(n_classes, dtype=torch.bool))


class ConfigurableRNMLTrainer(Trainer):
    def __init__(self, *args, cfg, neighbors_t, mask_t, proto_bank, warmup_steps, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        self.neighbors_t = neighbors_t
        self.mask_t = mask_t
        self.proto_bank = proto_bank
        self.warmup_steps = warmup_steps
        self.margins_t = torch.tensor(RANK_MARGINS, device=self.args.device)
        self.diag = {"eligible": 0, "total": 0, "active_margin": 0, "proto_active": 0, "repel_active": 0}

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs["labels"]
        attn = inputs["attention_mask"]
        need_h = self.cfg["proto_mode"] != "none"
        outputs = model(**inputs, output_hidden_states=need_h)
        logits = outputs.logits
        ce = F.cross_entropy(logits, labels)
        total = ce

        # 1. Ranked Neighbor Margin Loss (masked)
        lam_m = self.cfg["lambda_m"]
        if lam_m > 0:
            row_idx = self.neighbors_t[labels]  # [B, 5], -1 for invalid
            row_mask = self.mask_t[labels]      # [B, 5]
            safe_idx = row_idx.clamp_min(0)
            nbr_logits = logits.gather(1, safe_idx)
            m_vec = self.margins_t.to(logits.dtype).unsqueeze(0)
            adj = (nbr_logits + m_vec).masked_fill(~row_mask, float("-inf"))
            max_adj, _ = adj.max(dim=1)
            valid_rows = row_mask.any(dim=1)
            tgt_logits = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
            hinge = torch.where(valid_rows, torch.relu(max_adj - tgt_logits), torch.zeros_like(tgt_logits))
            if model.training and torch.is_grad_enabled():
                self.diag["active_margin"] += int((hinge.detach() > 0).sum().item())
            total = total + lam_m * hinge.mean()

        # 2. Prototype Loss (Attract-only or Contrastive Attract + Neighbor Repel)
        lam_p = self.cfg["lambda_p"]
        if need_h and lam_p > 0 and model.training and torch.is_grad_enabled():
            reps = pool_repr(outputs.hidden_states[-1], attn, self.cfg["proto_pool"])
            with torch.no_grad():
                probs = torch.softmax(logits.detach(), dim=-1)
                conf = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
                correct = logits.detach().argmax(dim=-1).eq(labels)
                thresh = self.cfg["conf_thresh"]
                if thresh < 0:
                    eligible = torch.ones_like(correct)
                elif thresh == 0.0:
                    eligible = correct
                else:
                    eligible = correct & conf.ge(thresh)
                old_centers = self.proto_bank.centers.detach().clone()
                old_init = self.proto_bank.initialized.detach().clone()
                init_match = old_init.index_select(0, labels) & eligible
                self.diag["total"] += int(labels.numel())
                self.diag["eligible"] += int(eligible.sum().item())

            proto_loss = logits.new_zeros(())
            if self.state.global_step >= self.warmup_steps and init_match.any():
                own_c = old_centers.index_select(0, labels[init_match])
                rep_e = reps[init_match]
                cos_own = F.cosine_similarity(rep_e, own_c, dim=-1)
                attract = 1.0 - cos_own
                if self.cfg["proto_mode"] == "contrast":
                    row_idx_e = self.neighbors_t[labels[init_match]]
                    row_mask_e = self.mask_t[labels[init_match]]
                    safe_idx_e = row_idx_e.clamp_min(0)
                    nbr_init = old_init[safe_idx_e] & row_mask_e
                    nbr_c = old_centers[safe_idx_e]  # [Be, 5, H]
                    cos_nbr = (rep_e.unsqueeze(1) * nbr_c).sum(dim=-1)  # [Be, 5]
                    repel_terms = torch.relu(cos_nbr - cos_own.unsqueeze(1) + 0.2)
                    repel_terms = repel_terms.masked_fill(~nbr_init, 0.0)
                    has_nbr_init = nbr_init.any(dim=1)
                    max_repel = torch.where(has_nbr_init, repel_terms.max(dim=1).values, torch.zeros_like(attract))
                    self.diag["repel_active"] += int((max_repel.detach() > 0).sum().item())
                    proto_loss = (attract + max_repel).mean()
                else:
                    proto_loss = attract.mean()
                self.diag["proto_active"] += int(init_match.sum().item())

            if self.state.global_step >= self.warmup_steps and eligible.any():
                with torch.no_grad():
                    for cid in labels[eligible].unique(sorted=True):
                        sel = eligible & labels.eq(cid)
                        bc = F.normalize(reps[sel].detach().mean(dim=0), p=2, dim=0)
                        cidx = int(cid.item())
                        if self.proto_bank.initialized[cidx]:
                            upd = 0.95 * self.proto_bank.centers[cidx] + 0.05 * bc
                            self.proto_bank.centers[cidx].copy_(F.normalize(upd, p=2, dim=0))
                        else:
                            self.proto_bank.centers[cidx].copy_(bc)
                            self.proto_bank.initialized[cidx] = True

            total = total + lam_p * proto_loss

        return (total, outputs) if return_outputs else total


def build_configs():
    # Stage A diagnostic ablation configs
    return {
        "standard_lora": {"graph": "none", "lambda_m": 0.0, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "rnml_v1": {"graph": "tfidf", "lambda_m": 0.10, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "rnml_v2_orig": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "attract", "proto_pool": "mean", "lambda_p": 0.01, "conf_thresh": 0.8},
        "v2_lp0.10_mean": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "attract", "proto_pool": "mean", "lambda_p": 0.10, "conf_thresh": 0.8},
        "v2_lp0.50_mean": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "attract", "proto_pool": "mean", "lambda_p": 0.50, "conf_thresh": 0.8},
        "v2_lp0.10_cls": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "attract", "proto_pool": "cls", "lambda_p": 0.10, "conf_thresh": 0.8},
        "v2_lp0.50_cls": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "attract", "proto_pool": "cls", "lambda_p": 0.50, "conf_thresh": 0.8},
        "v2_contrast_cls_lp0.10": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "contrast", "proto_pool": "cls", "lambda_p": 0.10, "conf_thresh": 0.8},
        "v2_contrast_cls_lp0.25": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "contrast", "proto_pool": "cls", "lambda_p": 0.25, "conf_thresh": 0.8},
        "v2_contrast_cls_lp0.10_c0.5": {"graph": "task_c1", "lambda_m": 0.10, "proto_mode": "contrast", "proto_pool": "cls", "lambda_p": 0.10, "conf_thresh": 0.5},
        "task_c2_lm0.10": {"graph": "task_c2", "lambda_m": 0.10, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "task_c1_lm0.05": {"graph": "task_c1", "lambda_m": 0.05, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "task_c1_lm0.25": {"graph": "task_c1", "lambda_m": 0.25, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "task_c2_lm0.25": {"graph": "task_c2", "lambda_m": 0.25, "proto_mode": "none", "proto_pool": "mean", "lambda_p": 0.0, "conf_thresh": 0.8},
        "rnml_v2_repaired_c2_contrast": {"graph": "task_c2", "lambda_m": 0.10, "proto_mode": "contrast", "proto_pool": "cls", "lambda_p": 0.10, "conf_thresh": 0.5},
    }


def make_hf_dataset(frame, tokenizer, y):
    tok = tokenizer(frame["text"].tolist(), truncation=True, padding="max_length", max_length=128)
    tok["labels"] = np.asarray(y, dtype=np.int64).tolist()
    return Dataset.from_dict(dict(tok))


def neighbor_errors(y, pred, graph, mask=None):
    wrong = y != pred
    if mask is None:
        in_nbr = (graph[y] == pred[:, None]).any(axis=1)
    else:
        in_nbr = ((graph[y] == pred[:, None]) & mask[y]).any(axis=1)
    return int((wrong & in_nbr).sum()), int((wrong & ~in_nbr).sum())


def run_single(dataset_name, cfg_name, cfg, seed, pool, val, train_y, val_y, graphs, tokenizer, n_classes):
    device = torch.device("cuda:0")
    reset_seeds(seed)
    base = AutoModelForSequenceClassification.from_pretrained(BACKBONE, num_labels=n_classes)
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["query", "value"], bias="none",
    )
    model = get_peft_model(base, lora_cfg).to(device)

    train_ds = make_hf_dataset(pool, tokenizer, train_y)
    val_ds = make_hf_dataset(val, tokenizer, val_y)

    if cfg["graph"] == "none":
        g_arr, g_mask = np.zeros((n_classes, 5), dtype=np.int64), np.zeros((n_classes, 5), dtype=bool)
    else:
        g_arr, g_mask = graphs[cfg["graph"]]

    neighbors_t = torch.tensor(g_arr, dtype=torch.long, device=device)
    mask_t = torch.tensor(g_mask, dtype=torch.bool, device=device)
    proto_bank = PrototypeBank(n_classes, model.config.hidden_size).to(device) if cfg["proto_mode"] != "none" else None
    warmup_steps = (len(pool) + 15) // 16

    with TemporaryDirectory(prefix="comp4153_t1_2_") as tmpdir:
        args = TrainingArguments(
            output_dir=tmpdir,
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            learning_rate=2e-4,
            warmup_ratio=0.06,
            seed=seed,
            data_seed=seed,
            fp16=False,
            save_strategy="no",
            logging_strategy="no",
            report_to="none",
            disable_tqdm=True,
            remove_unused_columns=False,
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
                logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
                preds.extend(logits.argmax(dim=-1).cpu().tolist())
        torch.cuda.synchronize()
        pred_s = time.perf_counter() - t1
        pred_mib = torch.cuda.max_memory_allocated() / 1024**2
        diag = dict(trainer.diag)

    pred_arr = np.asarray(preds, dtype=np.int64)
    acc = float(accuracy_score(val_y, pred_arr))
    f1 = float(f1_score(val_y, pred_arr, labels=list(range(n_classes)), average="macro", zero_division=0))
    tf_nbr, tf_non = neighbor_errors(val_y, pred_arr, graphs["tfidf"][0], graphs["tfidf"][1])
    tg_nbr, tg_non = neighbor_errors(val_y, pred_arr, graphs["task_c1"][0], graphs["task_c1"][1])

    res = {
        "dataset": dataset_name,
        "config": cfg_name,
        "seed": seed,
        "accuracy": acc,
        "macro_f1": f1,
        "errors": int((val_y != pred_arr).sum()),
        "tfidf_nbr_errors": tf_nbr,
        "tfidf_non_errors": tf_non,
        "task_nbr_errors": tg_nbr,
        "task_non_errors": tg_non,
        "train_seconds": train_s,
        "prediction_seconds": pred_s,
        "train_peak_mib": train_mib,
        "pred_peak_mib": pred_mib,
        "diagnostics": diag,
        "predictions": preds,
    }
    del model, trainer, proto_bank
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{dataset_name}] {cfg_name} s={seed}: Acc={100*acc:.2f}% F1={100*f1:.2f}% "
          f"(err={res['errors']}, task_nbr={tg_nbr}) | {train_s:.1f}s | {train_mib:.0f} MiB", flush=True)
    return res


def load_results():
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {"runs": {}, "graph_stats": {}}


def save_results(data):
    tmp = RESULTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(RESULTS_PATH)


def bootstrap_ci(truth, cand, ref, n_classes, draws=10_000):
    rng = np.random.default_rng(42)
    n = len(truth)
    diff = (cand == truth).astype(np.int8) - (ref == truth).astype(np.int8)
    d_acc, d_f1 = [], []
    for s in range(0, draws, 250):
        sz = min(250, draws - s)
        idx = rng.integers(n, size=(sz, n))
        offs = np.arange(sz)[:, None] * n_classes
        act = truth[idx]
        sup = np.bincount((act + offs).ravel(), minlength=sz * n_classes).reshape(sz, n_classes)
        def mf1(p):
            pr = p[idx]
            den = sup + np.bincount((pr + offs).ravel(), minlength=sz * n_classes).reshape(sz, n_classes)
            tp = np.bincount((act + offs).ravel(), weights=(pr == act).ravel(), minlength=sz * n_classes).reshape(sz, n_classes)
            return np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den > 0).mean(axis=1)
        d_acc.extend(diff[idx].mean(axis=1))
        d_f1.extend(mf1(cand) - mf1(ref))
    return (100 * np.quantile(d_acc, [0.025, 0.975])).tolist(), (100 * np.quantile(d_f1, [0.025, 0.975])).tolist()


def write_summary(data, contexts):
    lines = ["# T1-2 RNML v2 Mechanism Fix & Sensitivity Ablation Summary (Validation Only)\n"]
    runs = data["runs"]
    for ds in ("banking77", "clinc150"):
        lines.append(f"\n## {ds.upper()} Graph Stats\n")
        lines.append(json.dumps(data["graph_stats"][ds], indent=2))
        lines.append(f"\n\n## {ds.upper()} Seed 42 Diagnostic Sweep\n")
        lines.append("| Config | Acc % | Macro-F1 % | Total Err | Task-Graph Nbr Err | TF-IDF Nbr Err | Train s | Peak MiB |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        s42_rows = [r for r in runs.values() if r["dataset"] == ds and r["seed"] == 42]
        for r in s42_rows:
            lines.append(f"| {r['config']} | {100*r['accuracy']:.2f} | {100*r['macro_f1']:.2f} | {r['errors']} | "
                         f"{r['task_nbr_errors']} | {r['tfidf_nbr_errors']} | {r['train_seconds']:.1f} | {r['train_peak_mib']:.1f} |")

        # 3-seed summary if available
        by_cfg = {}
        for r in runs.values():
            if r["dataset"] == ds:
                by_cfg.setdefault(r["config"], {})[r["seed"]] = r
        multi = {c: sd for c, sd in by_cfg.items() if all(s in sd for s in (42, 123, 456))}
        if multi:
            lines.append(f"\n## {ds.upper()} 3-Seed Confirmation (42 / 123 / 456)\n")
            lines.append("| Config | Acc Mean ± SD % | F1 Mean ± SD % | Total Err (3-seed) | Task Nbr Err |")
            lines.append("|---|---:|---:|---:|---:|")
            for c, sd in multi.items():
                accs = [100 * sd[s]["accuracy"] for s in (42, 123, 456)]
                f1s = [100 * sd[s]["macro_f1"] for s in (42, 123, 456)]
                errs = sum(sd[s]["errors"] for s in (42, 123, 456))
                tnbr = sum(sd[s]["task_nbr_errors"] for s in (42, 123, 456))
                lines.append(f"| {c} | {np.mean(accs):.2f} ± {np.std(accs, ddof=1):.2f} | "
                             f"{np.mean(f1s):.2f} ± {np.std(f1s, ddof=1):.2f} | {errs} | {tnbr} |")
            # Paired McNemar + Holm + 10,000-draw Bootstrap CI vs standard_lora and rnml_v2_orig
            _, _, _, val_y, _, n_cls = contexts[ds]
            pair_rows = []
            for ref in ("standard_lora", "rnml_v2_orig"):
                if ref not in multi:
                    continue
                for cand in multi:
                    if cand == ref:
                        continue
                    for s in (42, 123, 456):
                        rp = np.asarray(multi[ref][s]["predictions"])
                        cp = np.asarray(multi[cand][s]["predictions"])
                        corr = int(((rp != val_y) & (cp == val_y)).sum())
                        reg = int(((rp == val_y) & (cp != val_y)).sum())
                        mp = float(binomtest(corr, corr + reg, p=0.5).pvalue) if corr + reg else 1.0
                        ci_acc, ci_f1 = bootstrap_ci(val_y, cp, rp, n_cls, draws=10_000)
                        d_acc = 100.0 * (multi[cand][s]["accuracy"] - multi[ref][s]["accuracy"])
                        d_f1 = 100.0 * (multi[cand][s]["macro_f1"] - multi[ref][s]["macro_f1"])
                        pair_rows.append((ref, cand, s, corr, reg, d_acc, ci_acc, d_f1, ci_f1, mp))
            if pair_rows:
                pvals = np.array([r[9] for r in pair_rows], dtype=float)
                order = np.argsort(pvals, kind="stable")
                adj = np.minimum(np.maximum.accumulate((len(pvals) - np.arange(len(pvals))) * pvals[order]), 1.0)
                holm = np.empty_like(pvals)
                holm[order] = adj
                lines.append(f"\n### {ds.upper()} Stage B Paired Comparisons (10,000-Draw Bootstrap & Family Holm)\n")
                lines.append("| Ref -> Cand | Seed | Corr/Reg | ΔAcc pp [95% CI] | ΔF1 pp [95% CI] | McNemar p | Holm p |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|")
                for row, hp in zip(pair_rows, holm):
                    ref, cand, s, corr, reg, da, ca, df1, cf1, mp = row
                    lines.append(f"| {ref} -> {cand} | {s} | {corr}/{reg} | {da:+.2f} [{ca[0]:+.2f}, {ca[1]:+.2f}] | "
                                 f"{df1:+.2f} [{cf1[0]:+.2f}, {cf1[1]:+.2f}] | {mp:.4f} | {hp:.4f} |")
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["a", "b", "all"], default="all")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    configs = build_configs()
    data = load_results()
    contexts = {}

    for ds in ("banking77", "clinc150"):
        pool, val, lbl2id = load_protocol_pool_val(ds)
        n_classes = len(lbl2id)
        train_y = pool["label"].map(lbl2id).to_numpy(dtype=np.int64)
        val_y = val["label"].map(lbl2id).to_numpy(dtype=np.int64)
        oof = load_frozen_oof(ds, pool, train_y)
        tf_g = build_tfidf_graph(pool, train_y, n_classes)
        tc1_g, tc1_m, tc1_h = build_task_graph(oof, n_classes, min_count=1, min_folds=1)
        oof_correct = sum(int(r["true_class_id"] == r["predicted_class_id"]) for r in oof)
        exp = EXPECTED_TASK_STATS[ds]
        assert oof_correct == exp["oof_correct"], f"{ds} OOF correct {oof_correct} != {exp['oof_correct']}"
        assert int(tc1_m.sum()) == exp["edges"] and int((~tc1_m.any(axis=1)).sum()) == exp["empty_rows"], (
            f"{ds} task graph stats mismatch: {int(tc1_m.sum())} edges, {int((~tc1_m.any(axis=1)).sum())} empty"
        )
        tc2_g, tc2_m, tc2_h = build_task_graph(oof, n_classes, min_count=2, min_folds=1)
        tf2_g, tf2_m, tf2_h = build_task_graph(oof, n_classes, min_count=2, min_folds=2)
        graphs = {
            "tfidf": (tf_g, np.ones_like(tf_g, dtype=bool)),
            "task_c1": (tc1_g, tc1_m),
            "task_c2": (tc2_g, tc2_m),
            "task_f2": (tf2_g, tf2_m),
        }
        data["graph_stats"][ds] = {
            "c1_edges": int(tc1_m.sum()), "c1_empty_rows": int((~tc1_m.any(axis=1)).sum()),
            "c2_edges": int(tc2_m.sum()), "c2_empty_rows": int((~tc2_m.any(axis=1)).sum()),
            "f2_edges": int(tf2_m.sum()), "f2_empty_rows": int((~tf2_m.any(axis=1)).sum()),
        }
        print(f"[{ds}] Graphs verified: {data['graph_stats'][ds]}", flush=True)
        contexts[ds] = (pool, val, train_y, val_y, graphs, n_classes)

    save_results(data)

    if args.stage in ("a", "all"):
        for ds in ("banking77", "clinc150"):
            pool, val, train_y, val_y, graphs, n_classes = contexts[ds]
            for cfg_name, cfg in configs.items():
                key = f"{ds}|{cfg_name}|42"
                if key not in data["runs"]:
                    data["runs"][key] = run_single(ds, cfg_name, cfg, 42, pool, val, train_y, val_y, graphs, tokenizer, n_classes)
                    save_results(data)

    if args.stage in ("b", "all"):
        # Rank Stage A candidates by mean Accuracy across B77 & C150 at Seed 42 (excluding baselines)
        baselines = ["standard_lora", "rnml_v1", "rnml_v2_orig"]
        cands = [c for c in configs if c not in baselines]
        scored = []
        for c in cands:
            r_b = data["runs"].get(f"banking77|{c}|42")
            r_c = data["runs"].get(f"clinc150|{c}|42")
            if r_b and r_c:
                scored.append((0.5 * (r_b["accuracy"] + r_c["accuracy"]), 0.5 * (r_b["macro_f1"] + r_c["macro_f1"]), c))
        scored.sort(reverse=True)
        top_cands = [c for _, _, c in scored[:3]]
        stage_b_cfgs = ["standard_lora", "rnml_v2_orig"] + top_cands
        print(f"Stage B selected configs for 3-seed confirmation: {stage_b_cfgs}", flush=True)
        for ds in ("banking77", "clinc150"):
            pool, val, train_y, val_y, graphs, n_classes = contexts[ds]
            for cfg_name in stage_b_cfgs:
                for seed in (42, 123, 456):
                    key = f"{ds}|{cfg_name}|{seed}"
                    if key not in data["runs"]:
                        data["runs"][key] = run_single(ds, cfg_name, configs[cfg_name], seed, pool, val, train_y, val_y, graphs, tokenizer, n_classes)
                        save_results(data)

    write_summary(data, contexts)
    print(f"T1-2 COMPLETE. Summary written to {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
