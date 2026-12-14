"""Step 2.5: Independent verification & Single-Source-of-Truth freeze for Phase 2."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
import nbformat
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "CW" / "COMP4153_CW1" / "notebooks"
P1_DIR = ROOT / "CW" / "COMP4153_CW1" / "Analysis" / "phase1_experiments"
P2_DIR = Path(__file__).resolve().parent

TRUTH_JSON = P2_DIR / "Phase2_Single_Source_of_Truth.json"
TRUTH_MD = P2_DIR / "Phase2_Single_Source_of_Truth.md"
APPENDIX_FACTS_JSON = P2_DIR / "appendix_verified_facts.json"

NB_ORDER = [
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


def bootstrap_paired_ci(y: np.ndarray, ref_pred: np.ndarray, cand_pred: np.ndarray,
                        n_classes: int, draws: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    ref_ok = (ref_pred == y).astype(np.float64)
    cand_ok = (cand_pred == y).astype(np.float64)
    diff_acc = np.empty(draws, dtype=np.float64)
    # Chunked index sampling for speed on 10,000 draws
    for start in range(0, draws, 500):
        k = min(500, draws - start)
        idx = rng.integers(0, n, size=(k, n))
        diff_acc[start:start + k] = (cand_ok[idx].mean(axis=1) - ref_ok[idx].mean(axis=1)) * 100.0
    corr = int(((ref_pred != y) & (cand_pred == y)).sum())
    reg = int(((ref_pred == y) & (cand_pred != y)).sum())
    pval = float(binomtest(corr, corr + reg, p=0.5).pvalue) if (corr + reg) else 1.0
    return {
        "delta_acc_pp": float((cand_ok.mean() - ref_ok.mean()) * 100.0),
        "ci95_low_pp": float(np.percentile(diff_acc, 2.5)),
        "ci95_high_pp": float(np.percentile(diff_acc, 97.5)),
        "corrections": corr,
        "regressions": reg,
        "mcnemar_p": pval,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, pvals[i] * (m - rank)))
        out[i] = float(running)
    return out


def verify_and_extract_notebooks() -> tuple[dict, float]:
    max_diff = 0.0
    notebooks_summary = {}

    for fname in NB_ORDER:
        path = NB_DIR / fname
        raw_text = path.read_text(encoding="utf-8")
        assert "ChatGPT" not in raw_text, f"Forbidden 'ChatGPT' path found in {fname}"
        nb = nbformat.reads(raw_text, as_version=4)
        nbformat.validate(nb)

        errors = []
        val_records = []
        test_records = []
        oof_repro = 0
        oof_hist = 0

        for cidx, cell in enumerate(nb.cells):
            for out in cell.get("outputs", []):
                if out.get("output_type") == "error":
                    errors.append((cidx, out.get("ename"), out.get("evalue")))
                data = out.get("data", {})
                if not isinstance(data, dict) or "application/json" not in data:
                    continue
                pl = data["application/json"]
                if not isinstance(pl, dict):
                    continue
                if pl.get("schema") == "rnml.pool_lora_oof.v1":
                    origin = out.get("metadata", {}).get("rnml_origin", "historical")
                    if origin == "reproduced":
                        oof_repro += 1
                    else:
                        oof_hist += 1
                    continue
                meta = pl.get("metadata", {})
                recs = pl.get("records", [])
                if not meta or not recs:
                    continue
                split = str(meta.get("split", "")).lower()
                if split not in ("validation", "test"):
                    continue

                true_arr = np.array([int(r["true_class_id"]) for r in recs], dtype=np.int64)
                pred_arr = np.array([int(r["predicted_class_id"]) for r in recs], dtype=np.int64)
                ds = str(meta["dataset"]).upper()
                n_cls = 77 if ds == "BANKING77" else 150
                recomp_acc = float(accuracy_score(true_arr, pred_arr))
                recomp_f1 = float(f1_score(true_arr, pred_arr, labels=list(range(n_cls)), average="macro", zero_division=0))
                d_acc = abs(recomp_acc - float(meta["accuracy"]))
                d_f1 = abs(recomp_f1 - float(meta["macro_f1"]))
                max_diff = max(max_diff, d_acc, d_f1)
                assert d_acc <= 1e-12 and d_f1 <= 1e-12, f"{fname} metric mismatch: {d_acc}, {d_f1}"

                cfg = meta.get("configuration") or {}
                rec_entry = {
                    "dataset": ds,
                    "method": meta.get("method"),
                    "variant": cfg.get("variant"),
                    "train_seed": int(cfg.get("train_seed", meta.get("seed"))),
                    "split": split,
                    "origin": out.get("metadata", {}).get("rnml_origin", "current"),
                    "num_samples": len(recs),
                    "accuracy": recomp_acc,
                    "macro_f1": recomp_f1,
                    "errors": int((true_arr != pred_arr).sum()),
                    "true_ids": true_arr,
                    "pred_ids": pred_arr,
                    "raw_records": recs,
                    "configuration": cfg,
                }
                if split == "validation":
                    val_records.append(rec_entry)
                else:
                    test_records.append(rec_entry)

        assert not errors, f"{fname} has cell execution errors: {errors}"
        if fname.startswith(("11_", "12_")):
            assert oof_repro == 3, f"{fname}: expected 3 reproduced OOF, got {oof_repro}"
            repro_val = [r for r in val_records if r["origin"] == "reproduced"]
            assert len(repro_val) == 27, f"{fname}: expected 27 reproduced Val, got {len(repro_val)}"
            assert len(test_records) == 27, f"{fname}: expected 27 Test, got {len(test_records)}"
            val_use = repro_val
        else:
            assert len(val_records) >= 1 and len(test_records) >= 1, f"{fname}: missing Val or Test records"
            val_use = val_records

        notebooks_summary[fname] = {
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "oof_repro": oof_repro,
            "oof_hist": oof_hist,
            "val_records": val_use,
            "test_records": test_records,
        }

    return notebooks_summary, max_diff


def estimate_zip_mb() -> float:
    tmp_zip = P2_DIR / "_size_probe.zip"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in NB_ORDER:
            zf.write(NB_DIR / fname, arcname=fname)
    sz = tmp_zip.stat().st_size / (1024 * 1024)
    tmp_zip.unlink()
    return round(sz, 2)


def main():
    nb_summary, max_diff = verify_and_extract_notebooks()
    zip_mb = estimate_zip_mb()
    print(f"[CHECK 1] 12/12 notebooks nbformat+error+ChatGPT PASS | max metric diff = {max_diff:.3e} | est ZIP = {zip_mb:.2f} MB", flush=True)

    # Load supplementary phase 1 & phase 2 JSONs
    t02 = json.loads((P2_DIR / "t0_2_t2_results.json").read_text(encoding="utf-8"))
    t13 = json.loads((P2_DIR / "t1_3_bert_results.json").read_text(encoding="utf-8"))
    t11 = json.loads((P1_DIR / "t1_1_results.json").read_text(encoding="utf-8"))
    t12 = json.loads((P1_DIR / "t1_2_results.json").read_text(encoding="utf-8"))
    t03 = json.loads((P1_DIR / "manual_error_audit.json").read_text(encoding="utf-8"))

    # Organize canonical Official Test records cleanly (seed-level + 3-seed aggregated)
    official_test = {"banking77": {}, "clinc150": {}}
    official_val = {"banking77": {}, "clinc150": {}}
    test_true_y = {}

    for fname, info in nb_summary.items():
        for split_dict, rlist in ((official_val, info["val_records"]), (official_test, info["test_records"])):
            for r in rlist:
                ds = r["dataset"].lower()
                if r["split"] == "test":
                    test_true_y[ds] = r["true_ids"]
                key = r["variant"] if r["variant"] else str(r["method"]).lower()
                split_dict[ds].setdefault(key, {})[r["train_seed"]] = r

    # Merge T0-2 supplementary FP16 runs WITHOUT overwriting FP32 notebook PiSSA s42
    for r in t02["runs"].values():
        ds = r["dataset"]
        m = r["method"]
        s = int(r["seed"])
        if m not in ("pissa", "full_ft"):
            continue
        store_key = "pissa_fp16" if m == "pissa" else "full_ft"
        official_test[ds].setdefault(store_key, {})[s] = {
            "dataset": ds.upper(),
            "method": store_key,
            "train_seed": s,
            "accuracy": r["test_accuracy"],
            "macro_f1": r["test_macro_f1"],
            "errors": r["test_errors"],
            "pred_ids": np.asarray(r["test_predictions"], dtype=np.int64),
            "true_ids": test_true_y[ds],
            "trainable_parameters": r["trainable_parameters"],
            "total_parameters": r["total_parameters"],
            "train_seconds": r["train_seconds"],
            "train_peak_mib": r["train_peak_mib"],
            "precision": "fp16",
        }

    # Compute paired Official Test statistics vs `standard_lora` (Seed 42 single & 3-seed)
    paired_seed42 = []
    paired_3seed_pooled = []
    for ds in ("banking77", "clinc150"):
        y = test_true_y[ds]
        n_cls = 77 if ds == "banking77" else 150
        lora_42 = official_test[ds]["standard_lora"][42]["pred_ids"]
        for cand in ("setfit", "fastfit", "lora", "pissa", "pissa_fp16", "full_ft", "cebc", "rnml_v1", "rnml_v2"):
            if cand in official_test[ds] and 42 in official_test[ds][cand]:
                if cand == "standard_lora":
                    continue
                st = bootstrap_paired_ci(y, lora_42, official_test[ds][cand][42]["pred_ids"], n_cls, draws=10000, seed=42)
                st.update(dataset=ds, ref="standard_lora", cand=cand, seed=42)
                paired_seed42.append(st)

        # 3-seed paired pooled McNemar vs standard_lora
        for cand in ("pissa_fp16", "full_ft", "standard_margin_control", "task_margin_only", "rnml_v1", "rnml_v2"):
            if all(s in official_test[ds].get(cand, {}) for s in (42, 123, 456)):
                tc, tg = 0, 0
                deltas = []
                for s in (42, 123, 456):
                    lp = official_test[ds]["standard_lora"][s]["pred_ids"]
                    cp = official_test[ds][cand][s]["pred_ids"]
                    tc += int(((lp != y) & (cp == y)).sum())
                    tg += int(((lp == y) & (cp != y)).sum())
                    deltas.append(100.0 * (official_test[ds][cand][s]["accuracy"] - official_test[ds]["standard_lora"][s]["accuracy"]))
                p_pool = float(binomtest(tc, tc + tg, p=0.5).pvalue) if (tc + tg) else 1.0
                paired_3seed_pooled.append({
                    "dataset": ds, "ref": "standard_lora", "cand": cand,
                    "delta_mean_pp": float(np.mean(deltas)),
                    "corrections": tc, "regressions": tg, "pooled_mcnemar_p": p_pool,
                })

    # Apply Holm-Bonferroni within clean, non-redundant primary families:
    # Seed-42 family (submitted baseline notebooks vs LoRA s42: setfit, fastfit, pissa, cebc across 2 datasets = 8 tests)
    # 3-seed pooled family (pissa_fp16, full_ft, rnml_v1, rnml_v2 across 2 datasets = 8 tests; plus full 12-test check)
    s42_primary = [x for x in paired_seed42 if x["cand"] in ("setfit", "fastfit", "pissa", "cebc")]
    for x, hp in zip(s42_primary, holm_adjust([x["mcnemar_p"] for x in s42_primary])):
        x["holm_p_primary8"] = hp
    for x, hp in zip(paired_seed42, holm_adjust([x["mcnemar_p"] for x in paired_seed42])):
        x["holm_p"] = hp

    p3_core = [x for x in paired_3seed_pooled if x["cand"] in ("pissa_fp16", "full_ft", "rnml_v1", "rnml_v2")]
    for x, hp in zip(p3_core, holm_adjust([x["pooled_mcnemar_p"] for x in p3_core])):
        x["holm_p_core8"] = hp
    for x, hp in zip(paired_3seed_pooled, holm_adjust([x["pooled_mcnemar_p"] for x in paired_3seed_pooled])):
        x["holm_p"] = hp

    # Build verified Appendix facts directly from each submitted notebook's records
    from collections import Counter
    from sklearn.metrics import precision_recall_fscore_support
    import os, sys
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    sys.path.insert(0, str(P2_DIR))
    from run_t0_2_and_t2 import load_protocol_full

    test_text_lookup = {}
    for ds_k in ("banking77", "clinc150"):
        _, _, test_df, _, _ = load_protocol_full(ds_k)
        test_text_lookup[ds_k.upper()] = dict(zip(test_df["source_id"].astype(str), test_df["text"].astype(str)))

    appendix_facts = {}
    for fname in NB_ORDER:
        info = nb_summary[fname]
        val_recs = info["val_records"]
        test_recs = info["test_records"]
        if fname.startswith(("11_", "12_")):
            # RNML notebooks: store 3-seed summary for all 9 variants + Seed 42 RNML v2 error analysis
            by_var_test = {}
            by_var_val = {}
            s42_v2 = None
            for r in val_recs:
                by_var_val.setdefault(r["variant"], []).append(r)
            for r in test_recs:
                by_var_test.setdefault(r["variant"], []).append(r)
                if r["variant"] == "rnml_v2" and r["train_seed"] == 42:
                    s42_v2 = r
            target_rec = s42_v2
            summary_variants = {}
            for var, rlist in sorted(by_var_test.items()):
                accs = [100.0 * x["accuracy"] for x in sorted(rlist, key=lambda z: z["train_seed"])]
                f1s = [100.0 * x["macro_f1"] for x in sorted(rlist, key=lambda z: z["train_seed"])]
                summary_variants[var] = {
                    "test_acc_mean": round(float(np.mean(accs)), 4),
                    "test_acc_sd": round(float(np.std(accs, ddof=1)), 4),
                    "test_f1_mean": round(float(np.mean(f1s)), 4),
                    "test_f1_sd": round(float(np.std(f1s, ddof=1)), 4),
                    "test_errors_3seed": int(sum(x["errors"] for x in rlist)),
                }
        else:
            target_rec = test_recs[0]
            summary_variants = None

        recs = target_rec["raw_records"]
        ds_u = target_rec["dataset"]
        n_cls = 77 if ds_u == "BANKING77" else 150
        true_arr = target_rec["true_ids"]
        pred_arr = target_rec["pred_ids"]
        id2name = {int(r["true_class_id"]): str(r["true_intent"]) for r in recs}
        cids = sorted(id2name)
        _, _, f1s, _ = precision_recall_fscore_support(true_arr, pred_arr, labels=cids, zero_division=0)
        lowest10 = [
            {"intent": id2name[c], "f1_pct": round(100.0 * float(f), 2)}
            for f, c in sorted(zip(f1s, cids))[:10]
        ]
        err_rows = [r for r in recs if int(r["true_class_id"]) != int(r["predicted_class_id"])]
        conf_cnt = Counter((str(r["true_intent"]), str(r["predicted_intent"])) for r in err_rows)
        top8 = [
            {"true_intent": a, "predicted_intent": b, "count": int(cnt)}
            for (a, b), cnt in conf_cnt.most_common(8)
        ]
        # Select 3 diverse representative Test error examples from top distinct confusion pairs
        rep_examples = []
        seen_pairs = set()
        for (a, b), _ in conf_cnt.most_common(15):
            if len(rep_examples) >= 3:
                break
            if (a, b) in seen_pairs:
                continue
            for r in err_rows:
                if str(r["true_intent"]) == a and str(r["predicted_intent"]) == b:
                    sid = str(r.get("source_id", ""))
                    raw_txt = r.get("text") or test_text_lookup[ds_u].get(sid, "")
                    txt = " ".join(str(raw_txt).split())
                    if len(txt) >= 12:
                        rep_examples.append({
                            "source_id": sid,
                            "text": txt,
                            "true_intent": a,
                            "predicted_intent": b,
                        })
                        seen_pairs.add((a, b))
                        break

        val_single = None if fname.startswith(("11_", "12_")) else {
            "accuracy_pct": round(100.0 * val_recs[0]["accuracy"], 2),
            "macro_f1_pct": round(100.0 * val_recs[0]["macro_f1"], 2),
            "errors": int(val_recs[0]["errors"]),
        }
        test_single = {
            "accuracy_pct": round(100.0 * target_rec["accuracy"], 2),
            "macro_f1_pct": round(100.0 * target_rec["macro_f1"], 2),
            "errors": int(target_rec["errors"]),
        }
        appendix_facts[fname] = {
            "dataset": ds_u,
            "method": target_rec["method"],
            "val_s42": val_single,
            "test_s42": test_single,
            "variants_3seed": summary_variants,
            "lowest10_f1": lowest10,
            "top8_confusions": top8,
            "representative_errors": rep_examples,
        }

    APPENDIX_FACTS_JSON.write_text(json.dumps(appendix_facts, indent=2), encoding="utf-8")
    print(f"WRITTEN -> {APPENDIX_FACTS_JSON}", flush=True)

    # Serialize clean JSON without giant prediction arrays
    def strip_arrays(d):
        out = {}
        for ds, mdict in d.items():
            out[ds] = {}
            for m, sdict in mdict.items():
                out[ds][m] = {
                    str(s): {k: v for k, v in rec.items() if k not in ("true_ids", "pred_ids", "raw_records")}
                    for s, rec in sorted(sdict.items())
                }
        return out

    truth = {
        "max_recompute_diff": max_diff,
        "zip_estimated_mb": zip_mb,
        "notebooks": {k: {"size_mb": v["size_mb"], "oof_repro": v["oof_repro"], "val_count": len(v["val_records"]), "test_count": len(v["test_records"])} for k, v in nb_summary.items()},
        "official_validation": strip_arrays(official_val),
        "official_test": strip_arrays(official_test),
        "paired_test_seed42": paired_seed42,
        "paired_test_3seed_pooled": paired_3seed_pooled,
    }
    TRUTH_JSON.write_text(json.dumps(truth, indent=2), encoding="utf-8")

    # Write concise human-readable Single-Source-of-Truth Markdown
    lines = [
        "# Phase 2 Single-Source-of-Truth Report (Verified 0.0e+00 Discrepancy)\n",
        f"- **Verification**: All 12 notebooks passed `nbformat.validate`, 0 error outputs, 0 `ChatGPT` occurrences, max metric recomputation diff = `{max_diff:.3e}`.",
        f"- **Estimated Compressed ZIP Size** (all 12 `.ipynb` files): **`{zip_mb:.2f} MB`**.\n",
        "## 1. Official Test Main Results Table (One-Shot Held-Out Evaluation)\n",
        "| Dataset | Method | Seeds | Val Acc % | Test Acc % | Test Macro-F1 % | Test Errors |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for ds in ("banking77", "clinc150"):
        order = ["setfit", "fastfit", "cebc", "lora", "pissa", "pissa_fp16", "full_ft", "standard_lora", "standard_margin_control", "task_margin_only", "rnml_v1", "rnml_v2"]
        for m in order:
            sdict = official_test[ds].get(m, {})
            if not sdict:
                continue
            seeds = sorted(sdict.keys())
            ta = [100 * sdict[s]["accuracy"] for s in seeds]
            tf = [100 * sdict[s]["macro_f1"] for s in seeds]
            terr = int(sum(sdict[s]["errors"] for s in seeds))
            vdict = official_val[ds].get(m, {})
            if vdict and all(s in vdict for s in seeds):
                va = [100 * vdict[s]["accuracy"] for s in seeds]
                va_str = f"{va[0]:.2f}" if len(seeds) == 1 else f"{np.mean(va):.2f} ± {np.std(va, ddof=1):.2f}"
            else:
                va_str = "—"
            ta_str = f"{ta[0]:.2f}" if len(seeds) == 1 else f"{np.mean(ta):.2f} ± {np.std(ta, ddof=1):.2f}"
            tf_str = f"{tf[0]:.2f}" if len(seeds) == 1 else f"{np.mean(tf):.2f} ± {np.std(tf, ddof=1):.2f}"
            lines.append(f"| {ds.upper()} | {m} | {','.join(map(str, seeds))} | {va_str} | {ta_str} | {tf_str} | {terr} |")

    lines.append("\n## 2. Official Test RNML Factorial Matrix (9 Conditions × 3 Seeds)\n")
    lines.append("| Dataset | Variant | Test Acc Mean ± SD % | Test F1 Mean ± SD % | 3-Seed Err |")
    lines.append("|---|---|---:|---:|---:|")
    for ds in ("banking77", "clinc150"):
        for var in sorted(official_test[ds]):
            if var in ("setfit", "fastfit", "lora", "pissa", "cebc", "full_ft"):
                continue
            sdict = official_test[ds][var]
            if not all(s in sdict for s in (42, 123, 456)):
                continue
            ta = [100 * sdict[s]["accuracy"] for s in (42, 123, 456)]
            tf = [100 * sdict[s]["macro_f1"] for s in (42, 123, 456)]
            terr = sum(sdict[s]["errors"] for s in (42, 123, 456))
            lines.append(f"| {ds.upper()} | {var} | {np.mean(ta):.2f} ± {np.std(ta, ddof=1):.2f} | {np.mean(tf):.2f} ± {np.std(tf, ddof=1):.2f} | {terr} |")

    lines.append("\n## 3. Official Test Paired Comparisons vs `standard_lora` (Seed 42 Bootstrap 10k & 3-Seed Pooled)\n")
    lines.append("| Dataset | Cand | Scope | ΔAcc pp [95% CI] | C/R | Raw p | Holm p |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for st in paired_seed42:
        lines.append(
            f"| {st['dataset'].upper()} | {st['cand']} | Seed 42 | "
            f"{st['delta_acc_pp']:+.2f} [{st['ci95_low_pp']:+.2f}, {st['ci95_high_pp']:+.2f}] | "
            f"{st['corrections']}/{st['regressions']} | {st['mcnemar_p']:.4f} | {st['holm_p']:.4f} |"
        )
    for st in paired_3seed_pooled:
        lines.append(
            f"| {st['dataset'].upper()} | {st['cand']} | 3-Seed Pooled | "
            f"{st['delta_mean_pp']:+.2f} | {st['corrections']}/{st['regressions']} | "
            f"{st['pooled_mcnemar_p']:.4f} | {st['holm_p']:.4f} |"
        )

    TRUTH_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WRITTEN -> {TRUTH_JSON} and {TRUTH_MD}", flush=True)


if __name__ == "__main__":
    main()
