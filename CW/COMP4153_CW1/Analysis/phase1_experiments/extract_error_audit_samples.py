"""Extract 86 five-method shared errors, >=24 RNML flips, and 20 matched-correct controls from notebooks 01-12."""

import hashlib
import json
import os
import re
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
HF_HOME = ROOT / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from datasets import load_dataset
from sklearn.model_selection import train_test_split

NB_DIR = ROOT / "CW" / "COMP4153_CW1" / "notebooks"
OUT_DIR = Path(__file__).resolve().parent
CLINC_LOCAL = ROOT / "CW" / "COMP4153_CW1" / "data" / "clinc150" / "data_full.json"
CLINC_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"


def normalize_text(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def text_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def load_validation_texts(dataset):
    if dataset == "BANKING77":
        raw = load_dataset("PolyAI/banking77")
        train = raw["train"].to_pandas().copy()
        test = raw["test"].to_pandas().copy()
        train["source_id"] = [f"banking77_train_{i}" for i in range(len(train))]
        train["text_sha256"] = train["text"].map(text_hash)
        test["source_id"] = [f"banking77_test_{i}" for i in range(len(test))]
        test["text_sha256"] = test["text"].map(text_hash)
        drop_hashes = set(test["text_sha256"])
        cleaned = train.loc[~train["text_sha256"].isin(drop_hashes)].copy()
        _, val = train_test_split(cleaned, test_size=0.10, random_state=42, stratify=cleaned["label"])
        return val.reset_index(drop=True)
    raw_bytes = CLINC_LOCAL.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == CLINC_SHA256
    data = json.loads(raw_bytes)
    rows = data["val"]
    # Keep only in-domain rows in exact JSON order (matching protocol v2.0)
    in_domain = [(txt, lbl, i) for i, (txt, lbl) in enumerate(rows) if lbl != "oos"]
    df = pd.DataFrame({
        "text": [t for t, _, _ in in_domain],
        "label_name": [l for _, l, _ in in_domain],
        "source_id": [f"clinc_validation_{i}" for _, _, i in in_domain],
    })
    df["text_sha256"] = df["text"].map(text_hash)
    return df


def read_baseline_payload(nb_name):
    nb = nbformat.read(str(NB_DIR / nb_name), as_version=4)
    found = []
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            pl = out.get("data", {}).get("application/json")
            if isinstance(pl, dict) and pl.get("metadata", {}).get("split") == "validation":
                found.append(pl)
    assert len(found) == 1, f"{nb_name}: expected 1 validation payload, got {len(found)}"
    df = pd.DataFrame(found[0]["records"]).set_index("source_id", drop=False)
    return found[0]["metadata"], df


def read_rnml_payloads(nb_name):
    nb = nbformat.read(str(NB_DIR / nb_name), as_version=4)
    records = {}
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            pl = out.get("data", {}).get("application/json")
            if not isinstance(pl, dict) or pl.get("metadata", {}).get("split") != "validation":
                continue
            cfg = pl["metadata"]["configuration"]
            var = cfg["variant"]
            if var == "student_proposed":
                var = "rnml_v1"
            seed = int(cfg["train_seed"])
            records[(var, seed)] = pd.DataFrame(pl["records"]).set_index("source_id", drop=False)
    return records


def extract_for_dataset(dataset, nb_map, rnml_nb):
    val_texts = load_validation_texts(dataset).set_index("source_id", drop=False)
    baselines = {}
    for m_name, nb_name in nb_map.items():
        _, df = read_baseline_payload(nb_name)
        baselines[m_name] = df

    rnml = read_rnml_payloads(rnml_nb)
    ref_df = baselines["LoRA"]
    assert len(ref_df) == len(val_texts)
    assert (ref_df.index == val_texts.index).all()
    assert (ref_df["text_sha256"] == val_texts["text_sha256"]).all()

    # Check shared errors across all 5 baselines
    wrong_mat = pd.DataFrame({m: ~df["correct"].astype(bool) for m, df in baselines.items()})
    all_wrong_mask = wrong_mat.all(axis=1)
    shared_ids = wrong_mat.index[all_wrong_mask].tolist()

    shared_rows = []
    same_wrong_count = 0
    for sid in shared_ids:
        preds = {m: str(baselines[m].at[sid, "predicted_intent"]) for m in baselines}
        same_wrong = len(set(preds.values())) == 1
        if same_wrong:
            same_wrong_count += 1
        shared_rows.append({
            "sample_group": "shared_error_5methods",
            "dataset": dataset,
            "source_id": sid,
            "text": val_texts.at[sid, "text"],
            "true_intent": str(ref_df.at[sid, "true_intent"]),
            "SetFit_pred": preds["SetFit"],
            "FastFit_pred": preds["FastFit"],
            "LoRA_pred": preds["LoRA"],
            "PiSSA_pred": preds["PiSSA"],
            "CEBC_pred": preds["CEBC"],
            "all_same_wrong_intent": same_wrong,
            "rnml_v1_s42_pred": str(rnml[("rnml_v1", 42)].at[sid, "predicted_intent"]),
            "rnml_v2_s42_pred": str(rnml[("rnml_v2", 42)].at[sid, "predicted_intent"]),
            "flip_type": "shared_5method_error",
        })

    # Extract RNML flips (corrections & regressions vs standard_lora across seeds 42/123/456)
    flip_candidates = []
    for sid in ref_df.index:
        true_int = str(ref_df.at[sid, "true_intent"])
        for var in ("rnml_v1", "rnml_v2"):
            for seed in (42, 123, 456):
                lora_ok = bool(rnml[("standard_lora", seed)].at[sid, "correct"])
                rnml_ok = bool(rnml[(var, seed)].at[sid, "correct"])
                if lora_ok != rnml_ok:
                    flip_candidates.append({
                        "dataset": dataset,
                        "source_id": sid,
                        "variant": var,
                        "seed": seed,
                        "direction": "correction" if (not lora_ok and rnml_ok) else "regression",
                        "true_intent": true_int,
                        "lora_pred": str(rnml[("standard_lora", seed)].at[sid, "predicted_intent"]),
                        "rnml_pred": str(rnml[(var, seed)].at[sid, "predicted_intent"]),
                        "text": val_texts.at[sid, "text"],
                    })

    # Pick >=12 balanced flips per dataset (unique source_ids, balanced corrections & regressions across v1 & v2)
    flip_df = pd.DataFrame(flip_candidates)
    selected_flips = []
    used_sids = set(shared_ids)
    for var in ("rnml_v1", "rnml_v2"):
        for direction in ("correction", "regression"):
            sub = flip_df[(flip_df["variant"] == var) & (flip_df["direction"] == direction)]
            # Prefer seed 42 or items appearing across multiple seeds
            counts = sub.groupby("source_id").size().to_dict()
            sub = sub.assign(multi_seed=sub["source_id"].map(counts)).sort_values(
                ["multi_seed", "seed", "source_id"], ascending=[False, True, True]
            )
            picked = 0
            for _, r in sub.iterrows():
                if r["source_id"] in used_sids:
                    continue
                used_sids.add(r["source_id"])
                selected_flips.append({
                    "sample_group": f"rnml_flip_{var}_{direction}",
                    "dataset": dataset,
                    "source_id": r["source_id"],
                    "text": r["text"],
                    "true_intent": r["true_intent"],
                    "SetFit_pred": str(baselines["SetFit"].at[r["source_id"], "predicted_intent"]),
                    "FastFit_pred": str(baselines["FastFit"].at[r["source_id"], "predicted_intent"]),
                    "LoRA_pred": r["lora_pred"],
                    "PiSSA_pred": str(baselines["PiSSA"].at[r["source_id"], "predicted_intent"]),
                    "CEBC_pred": str(baselines["CEBC"].at[r["source_id"], "predicted_intent"]),
                    "all_same_wrong_intent": False,
                    "rnml_v1_s42_pred": str(rnml[("rnml_v1", 42)].at[r["source_id"], "predicted_intent"]),
                    "rnml_v2_s42_pred": str(rnml[("rnml_v2", 42)].at[r["source_id"], "predicted_intent"]),
                    "flip_type": f"{var}_seed{r['seed']}_{direction} (lora={r['lora_pred']} -> rnml={r['rnml_pred']})",
                })
                picked += 1
                if picked >= 3:
                    break

    # Matched-correct controls: 10 per dataset from top shared-error true_intents where all 5 baselines are correct
    all_correct_mask = (~wrong_mat).all(axis=1)
    top_intents = pd.Series([r["true_intent"] for r in shared_rows]).value_counts().index.tolist()
    controls = []
    for intent in top_intents:
        cand = ref_df[all_correct_mask & (ref_df["true_intent"] == intent)]
        for sid in cand.index:
            if sid in used_sids:
                continue
            used_sids.add(sid)
            controls.append({
                "sample_group": "matched_correct_control",
                "dataset": dataset,
                "source_id": sid,
                "text": val_texts.at[sid, "text"],
                "true_intent": intent,
                "SetFit_pred": intent,
                "FastFit_pred": intent,
                "LoRA_pred": intent,
                "PiSSA_pred": intent,
                "CEBC_pred": intent,
                "all_same_wrong_intent": False,
                "rnml_v1_s42_pred": str(rnml[("rnml_v1", 42)].at[sid, "predicted_intent"]),
                "rnml_v2_s42_pred": str(rnml[("rnml_v2", 42)].at[sid, "predicted_intent"]),
                "flip_type": "matched_correct_control",
            })
            break
        if len(controls) >= 10:
            break

    print(f"{dataset}: shared_5method_errors={len(shared_rows)} (same_wrong={same_wrong_count}), "
          f"selected_flips={len(selected_flips)}, matched_controls={len(controls)}")
    return shared_rows, selected_flips, controls


if __name__ == "__main__":
    b77_shared, b77_flips, b77_ctrl = extract_for_dataset(
        "BANKING77",
        {
            "SetFit": "01_SetFit_banking77.ipynb",
            "FastFit": "03_FastFit_banking77.ipynb",
            "LoRA": "05_LoRA_banking77.ipynb",
            "PiSSA": "07_PiSSA_banking77.ipynb",
            "CEBC": "09_CEBC_banking77.ipynb",
        },
        "11_RNML_banking77.ipynb",
    )
    c150_shared, c150_flips, c150_ctrl = extract_for_dataset(
        "CLINC150",
        {
            "SetFit": "02_SetFit_clinc150.ipynb",
            "FastFit": "04_FastFit_clinc150.ipynb",
            "LoRA": "06_LoRA_clinc150.ipynb",
            "PiSSA": "08_PiSSA_clinc150.ipynb",
            "CEBC": "10_CEBC_clinc150.ipynb",
        },
        "12_RNML_clinc150.ipynb",
    )
    all_rows = b77_shared + c150_shared + b77_flips + c150_flips + b77_ctrl + c150_ctrl
    out_json = OUT_DIR / "extracted_error_samples.json"
    out_csv = OUT_DIR / "extracted_error_samples.csv"
    out_json.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved {len(all_rows)} rows to {out_json} and {out_csv}")
