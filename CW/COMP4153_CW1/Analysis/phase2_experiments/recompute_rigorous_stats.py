"""Recompute rigorous per-seed McNemar, fixed-seed item-cluster bootstrap, Holm-Bonferroni families,
seed direction consistency, descriptive flip counts, variant map, and claim-evidence matrix.

Reads frozen predictions strictly read-only without modifying any existing JSON/CSV or notebook outputs.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import nbformat
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[4]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

CW_DIR = ROOT / "CW" / "COMP4153_CW1"
NB_DIR = CW_DIR / "notebooks"
P1_DIR = CW_DIR / "Analysis" / "phase1_experiments"
P2_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(P1_DIR))
sys.path.insert(0, str(P2_DIR))
from run_t0_2_and_t2 import load_protocol_full

SEEDS = (42, 123, 456)

VARIANT_ROWS = [
    {
        "internal_id": "standard_lora",
        "paper_name": "LoRA",
        "legacy_paper_name": "Standard LoRA",
        "graph_source": "none",
        "margin_schedule": "none",
        "empty_row_mask": "N/A",
        "prototype_module": "none",
        "lambda_m": 0.00,
        "lambda_p": 0.00,
        "description": "Cross-entropy LoRA baseline (r=8, alpha=16 on Q/V)",
    },
    {
        "internal_id": "standard_margin_control",
        "paper_name": "Std. Margin",
        "legacy_paper_name": "Standard Margin (ctrl)",
        "graph_source": "all_negative_classes",
        "margin_schedule": "fixed_1.0_top1_dynamic",
        "empty_row_mask": "N/A",
        "prototype_module": "none",
        "lambda_m": 0.10,
        "lambda_p": 0.00,
        "description": "CE + generic top-1 hard-negative logit margin (delta=1.0, graph-free)",
    },
    {
        "internal_id": "rnml_v1",
        "paper_name": "RNML-L",
        "legacy_paper_name": "RNML v1",
        "graph_source": "pool_tfidf_top5",
        "margin_schedule": "ranked_(1.00,0.85,0.70,0.55,0.40)",
        "empty_row_mask": "all_valid",
        "prototype_module": "none",
        "lambda_m": 0.10,
        "lambda_p": 0.00,
        "description": "Lexical (1,2)-gram TF-IDF top-5 neighbour graph + ranked margin",
    },
    {
        "internal_id": "rnml_v2",
        "paper_name": "RNML",
        "legacy_paper_name": "RNML v2",
        "graph_source": "pool_3fold_oof_task_top5",
        "margin_schedule": "ranked_(1.00,0.85,0.70,0.55,0.40)",
        "empty_row_mask": "explicit_empty_row_mask",
        "prototype_module": "masked_mean_ema_conf0.80_m0.95_w1ep",
        "lambda_m": 0.10,
        "lambda_p": 0.01,
        "description": "Full RNML: Pool 3-fold OOF task graph + masked ranked margin + confidence-gated EMA prototypes",
    },
    {
        "internal_id": "task_margin_only",
        "paper_name": "RNML-T",
        "legacy_paper_name": "Task Margin Only",
        "graph_source": "pool_3fold_oof_task_top5",
        "margin_schedule": "ranked_(1.00,0.85,0.70,0.55,0.40)",
        "empty_row_mask": "explicit_empty_row_mask",
        "prototype_module": "none",
        "lambda_m": 0.10,
        "lambda_p": 0.00,
        "description": "Task-graph masked ranked margin without EMA prototype attraction",
    },
    {
        "internal_id": "tfidf_prototype",
        "paper_name": "RNML-L+P",
        "legacy_paper_name": "TF-IDF + Prototype",
        "graph_source": "pool_tfidf_top5",
        "margin_schedule": "ranked_(1.00,0.85,0.70,0.55,0.40)",
        "empty_row_mask": "all_valid",
        "prototype_module": "masked_mean_ema_conf0.80_m0.95_w1ep",
        "lambda_m": 0.10,
        "lambda_p": 0.01,
        "description": "Lexical TF-IDF top-5 graph + ranked margin + confidence-gated EMA prototypes",
    },
    {
        "internal_id": "component_ablation",
        "paper_name": "Fixed-1.0",
        "legacy_paper_name": "RNML Fixed 1.0 / RNML-Fixed",
        "graph_source": "pool_tfidf_top5",
        "margin_schedule": "fixed_(1.0,1.0,1.0,1.0,1.0)",
        "empty_row_mask": "all_valid",
        "prototype_module": "none",
        "lambda_m": 0.10,
        "lambda_p": 0.00,
        "description": "Lexical TF-IDF top-5 graph + uniform fixed margin 1.0 (unmatched mean)",
    },
    {
        "internal_id": "component_ablation_matched",
        "paper_name": "Fixed-0.7",
        "legacy_paper_name": "RNML Fixed 0.7 / Fixed-Match",
        "graph_source": "pool_tfidf_top5",
        "margin_schedule": "fixed_(0.7,0.7,0.7,0.7,0.7)",
        "empty_row_mask": "all_valid",
        "prototype_module": "none",
        "lambda_m": 0.10,
        "lambda_p": 0.00,
        "description": "Lexical TF-IDF top-5 graph + uniform fixed margin 0.7 (matched to ranked mean 0.7)",
    },
    {
        "internal_id": "random_control",
        "paper_name": "Random",
        "legacy_paper_name": "RNML-Random",
        "graph_source": "random_top5_non_self",
        "margin_schedule": "ranked_(1.00,0.85,0.70,0.55,0.40)",
        "empty_row_mask": "all_valid",
        "prototype_module": "none",
        "lambda_m": 0.10,
        "lambda_p": 0.00,
        "description": "Random non-self top-5 neighbour graph + ranked margin control",
    },
]

DISPLAY_NAME = {r["internal_id"]: r["paper_name"] for r in VARIANT_ROWS}
DISPLAY_NAME.update({
    "cebc": "CEBC",
    "setfit": "SetFit",
    "fastfit": "FastFit",
    "lora": "LoRA (s42 NB)",
    "pissa": "PiSSA",
    "pissa_fp16": "PiSSA (FP16)",
    "full_ft": "Full-FT (FP16)",
})


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, pvals[i] * (m - rank)))
        out[i] = float(running)
    return out


def paired_item_cluster_bootstrap(
    y: np.ndarray,
    text_hashes: list[str],
    ref_preds_by_seed: list[np.ndarray],
    cand_preds_by_seed: list[np.ndarray],
    draws: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float, int, int]:
    """Compute item-level mean difference d_i = mean_s(ok_cand[i,s] - ok_ref[i,s])
    and 10,000-draw paired cluster bootstrap 95% CI grouped by text_sha256.
    """
    diffs = []
    for rp, cp in zip(ref_preds_by_seed, cand_preds_by_seed):
        diffs.append((cp == y).astype(np.float64) - (rp == y).astype(np.float64))
    d_item = np.mean(diffs, axis=0)  # [N]

    # Group by text_sha256 so any duplicate surface forms are resampled as one cluster
    clusters: dict[str, list[int]] = {}
    for idx, h in enumerate(text_hashes):
        clusters.setdefault(h, []).append(idx)

    if len(clusters) == len(d_item):
        cluster_sums = d_item
        cluster_weights = np.ones(len(d_item), dtype=np.float64)
        n_clusters = len(d_item)
    else:
        c_list = list(clusters.values())
        cluster_sums = np.array([d_item[idxs].sum() for idxs in c_list], dtype=np.float64)
        cluster_weights = np.array([len(idxs) for idxs in c_list], dtype=np.float64)
        n_clusters = len(c_list)

    n_items = len(d_item)
    obs_mean = float(d_item.mean() * 100.0)
    rng = np.random.default_rng(seed)
    boot = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 500):
        k = min(500, draws - start)
        c_idx = rng.integers(0, n_clusters, size=(k, n_clusters))
        boot[start : start + k] = (cluster_sums[c_idx].sum(axis=1) / cluster_weights[c_idx].sum(axis=1)) * 100.0
    return obs_mean, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), n_items, n_clusters


def load_notebook_preds():
    nb_files = [
        "01_SetFit_banking77.ipynb",
        "02_SetFit_clinc150.ipynb",
        "03_FastFit_banking77.ipynb",
        "04_FastFit_clinc150.ipynb",
        "05_LoRA_banking77.ipynb",
        "06_LoRA_clinc150.ipynb",
        "07_PiSSA_banking77.ipynb",
        "08_PiSSA_clinc150.ipynb",
        "09_CEBC_banking77.ipynb",
        "10_CEBC_clinc150.ipynb",
        "11_RNML_banking77.ipynb",
        "12_RNML_clinc150.ipynb",
    ]
    data: dict[tuple[str, str, str, int], dict] = {}
    for fname in nb_files:
        nb = nbformat.read(str(NB_DIR / fname), as_version=4)
        for cell in nb.cells:
            for out in cell.get("outputs", []):
                pl = out.get("data", {}).get("application/json")
                if not isinstance(pl, dict) or "records" not in pl or "metadata" not in pl:
                    continue
                meta = pl["metadata"]
                split = str(meta.get("split", "")).lower()
                if split not in ("validation", "test"):
                    continue
                origin = out.get("metadata", {}).get("rnml_origin", "current")
                if fname.startswith(("11_", "12_")) and split == "validation" and origin != "reproduced":
                    continue
                ds = str(meta["dataset"]).lower()
                cfg = meta.get("configuration") or {}
                method = cfg.get("variant") or str(meta["method"]).lower()
                seed = int(cfg.get("train_seed", meta.get("seed")))
                recs = pl["records"]
                data[(ds, split, method, seed)] = {
                    "source_ids": [str(r["source_id"]) for r in recs],
                    "y_true": np.array([int(r["true_class_id"]) for r in recs], dtype=np.int64),
                    "y_pred": np.array([int(r["predicted_class_id"]) for r in recs], dtype=np.int64),
                    "accuracy": float(meta["accuracy"]),
                }
    return data


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    # 1. variant_map.csv
    write_csv(
        P2_DIR / "variant_map.csv",
        list(VARIANT_ROWS[0].keys()),
        VARIANT_ROWS,
    )

    # Load protocol ground truths & text hashes for cluster alignment verification
    proto = {}
    for ds in ("banking77", "clinc150"):
        pool, val, test, lbl2id, _ = load_protocol_full(ds)
        proto[(ds, "validation")] = {
            "source_ids": val["source_id"].astype(str).tolist(),
            "text_sha256": val["text_sha256"].astype(str).tolist(),
            "y": val["label"].map(lbl2id).to_numpy(dtype=np.int64),
        }
        proto[(ds, "test")] = {
            "source_ids": test["source_id"].astype(str).tolist(),
            "text_sha256": test["text_sha256"].astype(str).tolist(),
            "y": test["label"].map(lbl2id).to_numpy(dtype=np.int64),
        }

    nb_preds = load_notebook_preds()
    t02 = json.loads((P2_DIR / "t0_2_t2_results.json").read_text(encoding="utf-8"))["runs"]
    t11 = json.loads((P1_DIR / "t1_1_results.json").read_text(encoding="utf-8"))["runs"]
    t13_3ep = json.loads((P2_DIR / "t1_3_bert_results.json").read_text(encoding="utf-8"))["runs"]
    t13_6ep = json.loads((P2_DIR / "t1_3_bert_converged_results.json").read_text(encoding="utf-8"))["runs"]

    # Verify source_id & y_true alignment for every notebook payload against protocol
    for (ds, split, method, seed), rec in nb_preds.items():
        pr = proto[(ds, split)]
        assert rec["source_ids"] == pr["source_ids"], f"source_id mismatch: {ds} {split} {method} {seed}"
        assert np.array_equal(rec["y_true"], pr["y"]), f"y_true mismatch: {ds} {split} {method} {seed}"

    per_seed_rows: list[dict] = []
    cluster_rows: list[dict] = []
    consistency_rows: list[dict] = []
    flip_rows: list[dict] = []

    def eval_single_seed(
        family: str,
        regime: str,
        ds: str,
        split: str,
        ref_id: str,
        cand_id: str,
        seed: int,
        y: np.ndarray,
        rp: np.ndarray,
        cp: np.ndarray,
        precision: str,
    ) -> dict:
        corr = int(((rp != y) & (cp == y)).sum())
        reg = int(((rp == y) & (cp != y)).sum())
        pval = float(binomtest(corr, corr + reg, p=0.5).pvalue) if (corr + reg) else 1.0
        ref_acc = float((rp == y).mean() * 100.0)
        cand_acc = float((cp == y).mean() * 100.0)
        row = {
            "holm_family": family,
            "regime": regime,
            "dataset": ds,
            "split": split,
            "precision": precision,
            "seed": seed,
            "ref_id": ref_id,
            "ref_name": DISPLAY_NAME.get(ref_id, ref_id),
            "cand_id": cand_id,
            "cand_name": DISPLAY_NAME.get(cand_id, cand_id),
            "n_items": len(y),
            "ref_acc_pct": round(ref_acc, 4),
            "cand_acc_pct": round(cand_acc, 4),
            "delta_acc_pp": round(cand_acc - ref_acc, 4),
            "corrections": corr,
            "regressions": reg,
            "net_flips": corr - reg,
            "exact_mcnemar_p": pval,
        }
        per_seed_rows.append(row)
        return row

    def eval_3seed_group(
        family: str,
        regime: str,
        ds: str,
        split: str,
        ref_id: str,
        cand_id: str,
        y: np.ndarray,
        hashes: list[str],
        ref_by_s: list[np.ndarray],
        cand_by_s: list[np.ndarray],
        precision: str,
    ) -> None:
        seed_res = [
            eval_single_seed(family, regime, ds, split, ref_id, cand_id, s, y, rp, cp, precision)
            for s, rp, cp in zip(SEEDS, ref_by_s, cand_by_s)
        ]
        mean_d, ci_lo, ci_hi, n_items, n_clusters = paired_item_cluster_bootstrap(y, hashes, ref_by_s, cand_by_s)
        ref_accs = [r["ref_acc_pct"] for r in seed_res]
        cand_accs = [r["cand_acc_pct"] for r in seed_res]
        deltas = [r["delta_acc_pp"] for r in seed_res]
        pos_cnt = sum(1 for d in deltas if d > 0)
        neg_cnt = sum(1 for d in deltas if d < 0)
        tot_corr = sum(r["corrections"] for r in seed_res)
        tot_reg = sum(r["regressions"] for r in seed_res)

        cluster_rows.append({
            "holm_family": family,
            "regime": regime,
            "dataset": ds,
            "split": split,
            "precision": precision,
            "ref_id": ref_id,
            "ref_name": DISPLAY_NAME.get(ref_id, ref_id),
            "cand_id": cand_id,
            "cand_name": DISPLAY_NAME.get(cand_id, cand_id),
            "seeds": "42,123,456",
            "n_items": n_items,
            "n_text_clusters": n_clusters,
            "cand_acc_mean_pct": round(float(np.mean(cand_accs)), 4),
            "cand_acc_sd_pp": round(float(np.std(cand_accs, ddof=1)), 4),
            "ref_acc_mean_pct": round(float(np.mean(ref_accs)), 4),
            "ref_acc_sd_pp": round(float(np.std(ref_accs, ddof=1)), 4),
            "delta_mean_pp": round(mean_d, 4),
            "cluster_ci95_low_pp": round(ci_lo, 4),
            "cluster_ci95_high_pp": round(ci_hi, 4),
            "inference_target": "conditional_on_fixed_seed_set_42_123_456",
        })
        consistency_rows.append({
            "holm_family": family,
            "regime": regime,
            "dataset": ds,
            "split": split,
            "ref_id": ref_id,
            "ref_name": DISPLAY_NAME.get(ref_id, ref_id),
            "cand_id": cand_id,
            "cand_name": DISPLAY_NAME.get(cand_id, cand_id),
            "delta_s42_pp": round(deltas[0], 4),
            "delta_s123_pp": round(deltas[1], 4),
            "delta_s456_pp": round(deltas[2], 4),
            "mean_delta_pp": round(float(np.mean(deltas)), 4),
            "sd_delta_pp": round(float(np.std(deltas, ddof=1)), 4),
            "positive_seeds_of_3": pos_cnt,
            "negative_seeds_of_3": neg_cnt,
            "p_s42": seed_res[0]["exact_mcnemar_p"],
            "p_s123": seed_res[1]["exact_mcnemar_p"],
            "p_s456": seed_res[2]["exact_mcnemar_p"],
            "raw_p_lt_0_05_count": sum(1 for r in seed_res if r["exact_mcnemar_p"] < 0.05),
        })
        flip_rows.append({
            "regime": regime,
            "dataset": ds,
            "split": split,
            "ref_name": DISPLAY_NAME.get(ref_id, ref_id),
            "cand_name": DISPLAY_NAME.get(cand_id, cand_id),
            "sum_corrections_3seed": tot_corr,
            "sum_regressions_3seed": tot_reg,
            "net_flips_3seed": tot_corr - tot_reg,
            "note": "descriptive_only_not_independent_test",
        })

    # Family A: Seed-42 submitted baseline notebooks vs matched Seed-42 LoRA notebook (4 x 2 = 8 tests)
    for ds in ("banking77", "clinc150"):
        pr = proto[(ds, "test")]
        y, hashes = pr["y"], pr["text_sha256"]
        ref_42 = nb_preds[(ds, "test", "lora", 42)]["y_pred"]
        for cand in ("cebc", "setfit", "fastfit", "pissa"):
            cp_42 = nb_preds[(ds, "test", cand, 42)]["y_pred"]
            eval_single_seed("Family_A_Submitted_Baselines_s42", "Full-Pool Official Test", ds, "test", "lora", cand, 42, y, ref_42, cp_42, "native_nb")
            mean_d, ci_lo, ci_hi, n_items, n_clusters = paired_item_cluster_bootstrap(y, hashes, [ref_42], [cp_42])
            cluster_rows.append({
                "holm_family": "Family_A_Submitted_Baselines_s42",
                "regime": "Full-Pool Official Test (s42)",
                "dataset": ds,
                "split": "test",
                "precision": "native_nb",
                "ref_id": "lora",
                "ref_name": "LoRA (s42 NB)",
                "cand_id": cand,
                "cand_name": DISPLAY_NAME[cand],
                "seeds": "42",
                "n_items": n_items,
                "n_text_clusters": n_clusters,
                "cand_acc_mean_pct": round(float((cp_42 == y).mean() * 100.0), 4),
                "cand_acc_sd_pp": 0.0,
                "ref_acc_mean_pct": round(float((ref_42 == y).mean() * 100.0), 4),
                "ref_acc_sd_pp": 0.0,
                "delta_mean_pp": round(mean_d, 4),
                "cluster_ci95_low_pp": round(ci_lo, 4),
                "cluster_ci95_high_pp": round(ci_hi, 4),
                "inference_target": "single_seed_42_item_level",
            })

    # Family B1: Full-Pool 3-seed FP32 primary RNML/control comparisons vs standard_lora (4 x 2 x 3 = 24 tests)
    # Plus Family B2: Full-Pool 3-seed FP32 remaining ablation variants vs standard_lora (4 x 2 x 3 = 24 tests)
    # Plus Family B3: Full-Pool 3-seed FP16 references (pissa_fp16, full_ft) vs standard_lora (2 x 2 x 3 = 12 tests)
    for ds in ("banking77", "clinc150"):
        pr = proto[(ds, "test")]
        y, hashes = pr["y"], pr["text_sha256"]
        ref_by_s = [nb_preds[(ds, "test", "standard_lora", s)]["y_pred"] for s in SEEDS]
        for cand in ("standard_margin_control", "task_margin_only", "rnml_v1", "rnml_v2"):
            cand_by_s = [nb_preds[(ds, "test", cand, s)]["y_pred"] for s in SEEDS]
            eval_3seed_group("Family_B1_FullPool_Primary_3seed", "Full-Pool Official Test", ds, "test", "standard_lora", cand, y, hashes, ref_by_s, cand_by_s, "fp32")
        for cand in ("tfidf_prototype", "component_ablation", "component_ablation_matched", "random_control"):
            cand_by_s = [nb_preds[(ds, "test", cand, s)]["y_pred"] for s in SEEDS]
            eval_3seed_group("Family_B2_FullPool_Ablations_3seed", "Full-Pool Official Test", ds, "test", "standard_lora", cand, y, hashes, ref_by_s, cand_by_s, "fp32")
        for cand, src_m in (("pissa_fp16", "pissa"), ("full_ft", "full_ft")):
            cand_by_s = [np.asarray(t02[f"{ds}|{src_m}|{s}"]["test_predictions"], dtype=np.int64) for s in SEEDS]
            eval_3seed_group("Family_B3_FullPool_FP16_Refs_3seed", "Full-Pool Official Test", ds, "test", "standard_lora", cand, y, hashes, ref_by_s, cand_by_s, "fp16_vs_fp32")

    # Family C: Few-Shot Val (5-shot & 10-shot, 5 methods x 2 shots x 2 datasets x 3 seeds = 60 tests)
    for ds in ("banking77", "clinc150"):
        pr = proto[(ds, "validation")]
        y, hashes = pr["y"], pr["text_sha256"]
        for k in (5, 10):
            ref_by_s = [np.asarray(t11[f"{ds}|{k}|lora|{s}"]["predictions"], dtype=np.int64) for s in SEEDS]
            for cand in ("fastfit", "setfit", "pissa", "rnml_v1", "rnml_v2"):
                cand_by_s = [np.asarray(t11[f"{ds}|{k}|{cand}|{s}"]["predictions"], dtype=np.int64) for s in SEEDS]
                eval_3seed_group("Family_C_FewShot_Val_3seed", f"{k}-Shot Validation", ds, "validation", "lora", cand, y, hashes, ref_by_s, cand_by_s, "fp32")

    # Family D: BERT-base Second Backbone Official Test (3-ep under-converged & 6-ep converged, 2 x 2 x 2 x 3 = 24 tests)
    for regime, runs_dict in (("BERT-base 3-Ep Official Test", t13_3ep), ("BERT-base 6-Ep+Pooler Official Test", t13_6ep)):
        for ds in ("banking77", "clinc150"):
            pr = proto[(ds, "test")]
            y, hashes = pr["y"], pr["text_sha256"]
            ref_by_s = [np.asarray(runs_dict[f"{ds}|standard_lora|{s}"]["test_predictions"], dtype=np.int64) for s in SEEDS]
            for cand in ("rnml_v1", "rnml_v2"):
                cand_by_s = [np.asarray(runs_dict[f"{ds}|{cand}|{s}"]["test_predictions"], dtype=np.int64) for s in SEEDS]
                eval_3seed_group("Family_D_BERT_OfficialTest_3seed", regime, ds, "test", "standard_lora", cand, y, hashes, ref_by_s, cand_by_s, "fp16")

    # Exploratory Family E: Direct mechanism pairwise comparisons on Full-Pool Official Test (5 pairs x 2 datasets x 3 seeds = 30 tests)
    direct_pairs = (
        ("standard_margin_control", "task_margin_only"),      # Task graph vs generic top-1 margin
        ("task_margin_only", "rnml_v2"),                     # EMA prototype addition on task graph
        ("rnml_v1", "task_margin_only"),                     # Task graph vs lexical graph (no proto)
        ("tfidf_prototype", "rnml_v2"),                      # Task graph vs lexical graph (with proto)
        ("component_ablation_matched", "rnml_v1"),           # Ranked margin vs mean-matched fixed 0.7
    )
    for ds in ("banking77", "clinc150"):
        pr = proto[(ds, "test")]
        y, hashes = pr["y"], pr["text_sha256"]
        for ref_id, cand_id in direct_pairs:
            ref_by_s = [nb_preds[(ds, "test", ref_id, s)]["y_pred"] for s in SEEDS]
            cand_by_s = [nb_preds[(ds, "test", cand_id, s)]["y_pred"] for s in SEEDS]
            eval_3seed_group(
                "Family_E_Direct_Mechanism_Exploratory",
                "Full-Pool Official Test (Direct Mechanism)",
                ds,
                "test",
                ref_id,
                cand_id,
                y,
                hashes,
                ref_by_s,
                cand_by_s,
                "fp32",
            )

    # Apply pre-specified Holm-Bonferroni adjustment strictly within each family
    by_fam: dict[str, list[dict]] = {}
    for row in per_seed_rows:
        by_fam.setdefault(row["holm_family"], []).append(row)

    holm_rows: list[dict] = []
    for fam, frows in by_fam.items():
        adj = holm_adjust([r["exact_mcnemar_p"] for r in frows])
        for r, hp in zip(frows, adj):
            hr = dict(r)
            hr["family_size"] = len(frows)
            hr["holm_adjusted_p"] = hp
            hr["significant_holm_0_05"] = hp < 0.05
            holm_rows.append(hr)

    # Enrich consistency_rows with Holm-adjusted p-value counts (include ref_id to prevent collisions)
    holm_lookup = {
        (r["holm_family"], r["regime"], r["dataset"], r["ref_id"], r["cand_id"], r["seed"]): r["holm_adjusted_p"]
        for r in holm_rows
    }
    for cr in consistency_rows:
        hps = [holm_lookup[(cr["holm_family"], cr["regime"], cr["dataset"], cr["ref_id"], cr["cand_id"], s)] for s in SEEDS]
        cr["holm_p_s42"] = hps[0]
        cr["holm_p_s123"] = hps[1]
        cr["holm_p_s456"] = hps[2]
        cr["holm_p_lt_0_05_count"] = sum(1 for hp in hps if hp < 0.05)

    write_csv(P2_DIR / "per_seed_mcnemar.csv", list(per_seed_rows[0].keys()), per_seed_rows)
    write_csv(P2_DIR / "paired_cluster_bootstrap.csv", list(cluster_rows[0].keys()), cluster_rows)
    write_csv(P2_DIR / "holm_corrected_tests.csv", list(holm_rows[0].keys()), holm_rows)
    write_csv(P2_DIR / "seed_direction_consistency.csv", list(consistency_rows[0].keys()), consistency_rows)
    write_csv(P2_DIR / "descriptive_flip_counts.csv", list(flip_rows[0].keys()), flip_rows)

    # Claim-evidence traceability matrix
    claims = [
        {"claim_id": "C1", "section": "Sec. V-A / Table III", "claim_summary": "Full-pool RoBERTa PEFT (LoRA/RNML/Std. Margin) outperforms FastFit, SetFit, and CEBC on single-pass Official Test (s42 Holm p<=0.0086 except B77 FastFit Holm p=0.0828).", "artifact": "notebooks/01-10, paired_cluster_bootstrap.csv, holm_corrected_tests.csv", "split": "Official Test", "seeds": "42", "status": "PASS"},
        {"claim_id": "C2", "section": "Sec. V-A / Table III", "claim_summary": "On full-pool B77 Test, RNML beats LoRA on 3/3 seeds (+0.26/+0.29/+0.19 pp, cluster CI [+0.06, +0.43] pp), but 0/3 seeds reach individual McNemar significance (raw p>=0.1078) and Std. Margin (+0.32 pp, CI [+0.10, +0.55]) & RNML-T (+0.28 pp, CI [+0.10, +0.47]) match or exceed it without prototypes.", "artifact": "notebooks/11-12, paired_cluster_bootstrap.csv, seed_direction_consistency.csv", "split": "Official Test", "seeds": "42,123,456", "status": "PASS"},
        {"claim_id": "C3", "section": "Sec. V-A / Table III", "claim_summary": "On full-pool C150 Test, all nine ablation conditions cluster within 0.10 pp (95.01-95.11%), with all cluster CIs spanning zero.", "artifact": "notebooks/12, paired_cluster_bootstrap.csv", "split": "Official Test", "seeds": "42,123,456", "status": "PASS"},
        {"claim_id": "C4", "section": "Sec. V-B / Few-Shot", "claim_summary": "On C150 5/10-shot Val (FP32, K-shot support OOF graph), FastFit leads overall; RNML improves over LoRA (+0.96 pp 5-shot, 3/3 raw p<0.05; +0.63 pp 10-shot, 2/3 Holm p<0.05), but Val-only without Test or generic margin controls.", "artifact": "t1_1_results.json, holm_corrected_tests.csv", "split": "Validation (Dev)", "seeds": "42,123,456", "status": "QUALIFIED"},
        {"claim_id": "C5", "section": "Sec. V-B / BERT", "claim_summary": "Under 3-epoch FP16 BERT-base recipe, RNML yields +2.13 pp mean on B77 (s42 -1.66 pp, p_raw=0.0440, non-significant at Family-D Holm p=0.749; s123/s456 +4.94/+3.12 pp Holm p<=0.0085) and +1.07 pp on C150; under 6-epoch+pooler+LR3e-4 recipe, RNML returns to near-null parity (+0.05 / -0.04 pp). Recipe-associated differences, not single-factor horizon isolation.", "artifact": "t1_3_bert_results.json, t1_3_bert_converged_results.json, seed_direction_consistency.csv", "split": "Official Test", "seeds": "42,123,456", "status": "QUALIFIED"},
        {"claim_id": "C6", "section": "Sec. V-C / Audit", "claim_summary": "All 86 five-method shared Val errors span 4 categories including Other/Uncertain (B77 6.5%, C150 22.5%) and Suspected Annotation Error (B77 6.5%, C150 27.5%); single-annotator conditioned audit bounds closed-set interpretability without extrapolating dataset noise rates.", "artifact": "manual_error_audit.csv, manual_error_audit_report.md", "split": "Validation", "seeds": "N/A (5-method overlap)", "status": "PASS"},
        {"claim_id": "C7", "section": "Sec. V-D / Efficiency & Geometry", "claim_summary": "OOF graph construction adds 360.3 s (B77) / 490.0 s (C150) upfront (first-run total 3.21x LoRA; amortized +120.1/+163.3 s over 3 seeds). Under matched FP16 seed-42 3-ep schedule (different LR/WD for Full-FT vs PEFT), Full-FT shows lower CLS cosine anisotropy and higher 15-bin ECE than PEFT (descriptive association only).", "artifact": "t0_2_t2_results.json, notebooks/11-12", "split": "Official Test", "seeds": "42 (T2) / 42,123,456", "status": "QUALIFIED"},
        {"claim_id": "C8", "section": "Sec. V-A / Table IV (Family E)", "claim_summary": "Across 5 direct mechanism pairs (RNML-T vs Std. Margin, RNML vs RNML-T, RNML-T vs RNML-L, RNML vs RNML-L+P, RNML-L vs Fixed-0.7) on full-pool Official Test (30 tests), all 10 conditional item-cluster 95% CIs span zero and all Family-E Holm p=1.0000 (raw p>=0.0636). Non-significance does not establish equivalence.", "artifact": "notebooks/11-12, paired_cluster_bootstrap.csv, holm_corrected_tests.csv", "split": "Official Test", "seeds": "42,123,456", "status": "PASS"},
    ]
    write_csv(P2_DIR / "claim_evidence.csv", list(claims[0].keys()), claims)

    print("GENERATED 7 CSVs in", P2_DIR)
    for fn in ("variant_map.csv", "per_seed_mcnemar.csv", "paired_cluster_bootstrap.csv", "holm_corrected_tests.csv", "seed_direction_consistency.csv", "descriptive_flip_counts.csv", "claim_evidence.csv"):
        p = P2_DIR / fn
        print(f"  {fn}: {len(p.read_text(encoding='utf-8').splitlines()) - 1} rows")


if __name__ == "__main__":
    main()
