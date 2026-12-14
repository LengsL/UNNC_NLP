"""Step 3: Locked-environment SetFit Validation regression check (Seed 42, Full Pool -> Validation, FINAL_TEST=False)."""

import gc
import hashlib
import json
import os
import random
import re
import time
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[4]
HF_HOME = ROOT / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from setfit import SetFitModel, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

OUT_PATH = Path(__file__).resolve().parent / "setfit_regression.json"
CLINC_LOCAL = ROOT / "CW" / "COMP4153_CW1" / "data" / "clinc150" / "data_full.json"
CLINC_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"

BACKBONE = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42
BATCH_SIZE = 16
NUM_EPOCHS = 1
NUM_ITERATIONS = 5
BODY_LEARNING_RATE = 2e-5
HISTORICAL = {
    "banking77": {"acc": 0.8650, "f1": 0.856228},
    "clinc150": {"acc": 0.9287, "f1": 0.928094},
}


def normalize_text(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def text_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def build_pool_val(dataset_name):
    if dataset_name == "banking77":
        raw = load_dataset("PolyAI/banking77")
        train = raw["train"].to_pandas().copy()
        test = raw["test"].to_pandas().copy()
        train["source_id"] = [f"banking77_train_{i}" for i in range(len(train))]
        train["text_sha256"] = train["text"].map(text_hash)
        test["text_sha256"] = test["text"].map(text_hash)
        cleaned = train.loc[~train["text_sha256"].isin(set(test["text_sha256"]))].copy()
        pool, val = train_test_split(cleaned, test_size=0.10, random_state=42, stratify=cleaned["label"])
        assert len(pool) == 8996 and len(val) == 1000
        return pool.reset_index(drop=True), val.reset_index(drop=True)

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
    assert len(pool) == 14995 and len(val) == 3000
    return pool, val.reset_index(drop=True)


def run_one(dataset_name):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    pool, val = build_pool_val(dataset_name)
    labels = sorted(pool["label"].unique().tolist())
    lbl2id = {l: i for i, l in enumerate(labels)}
    train_y = pool["label"].map(lbl2id).to_numpy(dtype=np.int64)
    val_y = val["label"].map(lbl2id).to_numpy(dtype=np.int64)

    train_ds = Dataset.from_dict({"text": pool["text"].tolist(), "label": train_y.tolist()})
    model = SetFitModel.from_pretrained(BACKBONE)
    auto_model = getattr(model.model_body[0], "auto_model", None)
    if auto_model is not None and hasattr(auto_model, "set_use_kernels"):
        auto_model.set_use_kernels(False)
    with TemporaryDirectory(prefix="comp4153_setfit_reg_") as tmpdir:
        args = TrainingArguments(
            output_dir=tmpdir,
            batch_size=BATCH_SIZE,
            num_epochs=NUM_EPOCHS,
            num_iterations=NUM_ITERATIONS,
            body_learning_rate=BODY_LEARNING_RATE,
            seed=SEED,
            report_to="none",
            save_strategy="no",
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        trainer = Trainer(model=model, args=args, train_dataset=train_ds)
        trainer.train()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_s = time.perf_counter() - t0
        train_mib = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else None

        body_total = sum(p.numel() for p in model.model_body.parameters())
        body_train = sum(p.numel() for p in model.model_body.parameters() if p.requires_grad)
        head_params = int(model.model_head.coef_.size + model.model_head.intercept_.size) if hasattr(model.model_head, "coef_") else 0

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        pred = model.predict(val["text"].tolist())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pred_s = time.perf_counter() - t1
        pred_mib = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else None

    pred = np.asarray(pred.detach().cpu().tolist() if isinstance(pred, torch.Tensor) else list(pred), dtype=np.int64)
    acc = float(accuracy_score(val_y, pred))
    f1 = float(f1_score(val_y, pred, average="macro", zero_division=0))
    hist = HISTORICAL[dataset_name]
    res = {
        "dataset": dataset_name,
        "split": "validation",
        "seed": SEED,
        "train_size": len(pool),
        "val_size": len(val),
        "accuracy": acc,
        "macro_f1": f1,
        "hist_accuracy": hist["acc"],
        "hist_macro_f1": hist["f1"],
        "delta_acc_pp": 100.0 * (acc - hist["acc"]),
        "delta_f1_pp": 100.0 * (f1 - hist["f1"]),
        "trainable_parameters": body_train + head_params,
        "total_parameters": body_total + head_params,
        "train_seconds": train_s,
        "prediction_seconds": pred_s,
        "train_peak_allocated_mib": train_mib,
        "prediction_peak_allocated_mib": pred_mib,
    }
    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{dataset_name}] Acc={100*acc:.2f}% (hist {100*hist['acc']:.2f}%, delta={res['delta_acc_pp']:+.2f} pp) | "
          f"F1={100*f1:.2f}% | {train_s:.1f}s | {train_mib:.1f} MiB", flush=True)
    return res


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required for SetFit regression"
    versions = {p: metadata.version(p) for p in ["torch", "setfit", "sentence-transformers", "transformers", "datasets", "scikit-learn"]}
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "versions": versions,
        "results": {ds: run_one(ds) for ds in ("banking77", "clinc150")},
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}", flush=True)
