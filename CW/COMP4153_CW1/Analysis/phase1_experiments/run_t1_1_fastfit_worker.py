"""Subprocess worker for T1-1 FastFit few-shot training & Validation evaluation (RTX 4070)."""

import argparse
import gc
import inspect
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
from fastfit import FastFitTrainer
from sklearn.metrics import accuracy_score, f1_score
from transformers import Trainer as HFTrainer, default_data_collator


class MemoryTrainer(HFTrainer):
    def save_model(self, *args, **kwargs):
        pass
    def save_metrics(self, *args, **kwargs):
        pass
    def save_state(self, *args, **kwargs):
        pass
    def _save_checkpoint(self, *args, **kwargs):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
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
    val_ds = Dataset.from_dict({"text": val_df["text"].tolist(), "label": val_df["class_id"].tolist()})
    val_y = val_df["class_id"].to_numpy(dtype=np.int64)

    class WorkerFastFitTrainer(FastFitTrainer):
        def set_data(self):
            super().set_data()
            self.labels_mapping = {i: str(name).replace("_", " ") for i, name in enumerate(
                train_df.sort_values("class_id").drop_duplicates("class_id")["intent"].tolist()
            )}

        def preprocess_data(self):
            tn = self.data_args.task_name
            self.data_args.task_name = None
            try:
                return super().preprocess_data()
            finally:
                self.data_args.task_name = tn

        def set_trainer(self):
            self.tokenizer.model_input_names = [
                "query_input_ids", "query_attention_mask", "doc_input_ids", "doc_attention_mask"
            ]
            kwargs = dict(
                model=self.model, args=self.training_args, train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset, data_collator=default_data_collator,
            )
            name = "processing_class" if "processing_class" in inspect.signature(HFTrainer.__init__).parameters else "tokenizer"
            kwargs[name] = self.tokenizer
            self.trainer = MemoryTrainer(**kwargs)

    with TemporaryDirectory(prefix="comp4153_t1_1_ff_") as tmpdir:
        runner = WorkerFastFitTrainer(
            train_dataset=train_ds,
            validation_dataset=val_ds,
            model_name_or_path="roberta-base",
            label_column_name="label",
            text_column_name="text",
            num_train_epochs=args.epochs,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            max_text_length=128,
            num_repeats=4,
            clf_loss_factor=0.1,
            optim="adafactor",
            seed=args.seed,
            data_seed=args.seed,
            fp16=False,
            bf16=False,
            pad_to_max_length=True,
            dataloader_drop_last=False,
            save_strategy="no",
            logging_strategy="no",
            report_to=[],
            disable_tqdm=True,
            overwrite_output_dir=True,
            output_dir=tmpdir,
            logging_dir=tmpdir,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        runner.trainer.train()
        torch.cuda.synchronize()
        train_s = time.perf_counter() - t0
        train_mib = torch.cuda.max_memory_allocated() / 1024**2

        model = runner.model
        model.eval()
        device = next(model.parameters()).device
        max_len = len(runner.train_dataset[0]["query_input_ids"])
        preds = []
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(val_df), 16):
                toks = runner.tokenizer(
                    val_df["text"].iloc[start:start + 16].tolist(),
                    padding=True, truncation=True, max_length=max_len,
                    return_attention_mask=True, return_tensors="pt",
                )
                scores = model.inference_forward(toks["input_ids"].to(device), toks["attention_mask"].to(device))
                preds.extend(scores.argmax(dim=1).cpu().tolist())
        torch.cuda.synchronize()
        pred_s = time.perf_counter() - t1
        pred_mib = torch.cuda.max_memory_allocated() / 1024**2

    pred_arr = np.asarray(preds, dtype=np.int64)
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
    del runner, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
