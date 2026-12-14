"""Subprocess worker for T1-1 SetFit few-shot training & Validation evaluation (RTX 4070)."""

import argparse
import gc
import json
import os
import random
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

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from setfit import SetFitModel, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-classes", type=int, required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)
    train_ds = Dataset.from_dict({"text": train_df["text"].tolist(), "label": train_df["class_id"].tolist()})
    val_y = val_df["class_id"].to_numpy(dtype=np.int64)

    model = SetFitModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    auto_model = getattr(model.model_body[0], "auto_model", None)
    if auto_model is not None and hasattr(auto_model, "set_use_kernels"):
        auto_model.set_use_kernels(False)
    with TemporaryDirectory(prefix="comp4153_t1_1_sf_") as tmpdir:
        targs = TrainingArguments(
            output_dir=tmpdir,
            batch_size=16,
            num_epochs=1,
            num_iterations=5,
            body_learning_rate=2e-5,
            seed=args.seed,
            report_to="none",
            save_strategy="no",
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        trainer = Trainer(model=model, args=targs, train_dataset=train_ds)
        trainer.train()
        torch.cuda.synchronize()
        train_s = time.perf_counter() - t0
        train_mib = torch.cuda.max_memory_allocated() / 1024**2

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        pred = model.predict(val_df["text"].tolist())
        torch.cuda.synchronize()
        pred_s = time.perf_counter() - t1
        pred_mib = torch.cuda.max_memory_allocated() / 1024**2

    pred_arr = np.asarray(pred.detach().cpu().tolist() if isinstance(pred, torch.Tensor) else list(pred), dtype=np.int64)
    out = {
        "accuracy": float(accuracy_score(val_y, pred_arr)),
        "macro_f1": float(f1_score(val_y, pred_arr, labels=list(range(args.n_classes)), average="macro", zero_division=0)),
        "errors": int((val_y != pred_arr).sum()),
        "train_seconds": train_s,
        "prediction_seconds": pred_s,
        "train_peak_mib": train_mib,
        "pred_peak_mib": pred_mib,
        "predictions": pred_arr.tolist(),
    }
    Path(args.out_json).write_text(json.dumps(out), encoding="utf-8")
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
