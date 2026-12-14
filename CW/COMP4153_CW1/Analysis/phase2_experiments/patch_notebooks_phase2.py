"""Pre-test Phase 2 notebook patcher for notebooks 01-12."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import nbformat


ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "CW" / "COMP4153_CW1" / "notebooks"


def get_source(cell) -> str:
    src = cell.get("source", [])
    return "".join(src) if isinstance(src, list) else src


def set_source(cell, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def replace_once(src: str, target: str, replacement: str, label: str) -> str:
    if target not in src:
        raise ValueError(f"Target not found in {label}: {target[:80]!r}")
    if src.count(target) != 1:
        raise ValueError(f"Target not unique ({src.count(target)}x) in {label}: {target[:80]!r}")
    return src.replace(target, replacement, 1)


def refactor_publish_cell(src: str, label: str, test_trigger: str) -> str:
    if "def publish_split(" in src:
        # Still ensure trigger exists if needed
        return src

    src = replace_once(
        src,
        "def publish_validation(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n"
        "                       *, dataset, seed, shot_budget, version, expected_size):",
        "def publish_split(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n"
        "                  *, dataset, seed, shot_budget, version, expected_size, split_name=\"validation\"):",
        label,
    )
    src = replace_once(
        src,
        "raise ValueError(f\"{dataset}/{method}: Validation Source ID order, uniqueness or row count differs.\")",
        "raise ValueError(f\"{dataset}/{method}: {split_name} Source ID order, uniqueness or row count differs.\")",
        label,
    )
    src = replace_once(
        src,
        "raise ValueError(f\"{dataset}/{method}: Invalid Validation label arrays {true.shape}, {pred.shape}.\")",
        "raise ValueError(f\"{dataset}/{method}: Invalid {split_name} label arrays {true.shape}, {pred.shape}.\")",
        label,
    )
    src = replace_once(
        src,
        "raise ValueError(f\"{dataset}/{method}: Validation class IDs or intent mapping differ.\")",
        "raise ValueError(f\"{dataset}/{method}: {split_name} class IDs or intent mapping differ.\")",
        label,
    )
    src = replace_once(
        src,
        "raise ValueError(f\"{dataset}/{method}: encoded Validation labels or intent names differ from protocol.\")",
        "raise ValueError(f\"{dataset}/{method}: encoded {split_name} labels or intent names differ from protocol.\")",
        label,
    )
    src = replace_once(
        src,
        "raise ValueError(f\"{dataset}/{method}: records do not reproduce the original Validation metrics.\")",
        "raise ValueError(f\"{dataset}/{method}: records do not reproduce the {split_name} metrics.\")",
        label,
    )
    src = replace_once(
        src,
        "split=\"validation\",protocol_version=version,num_samples=len(rows),**metrics)",
        "split=split_name,protocol_version=version,num_samples=len(rows),**metrics)",
        label,
    )
    src = replace_once(
        src,
        "display({\"application/json\":payload,\"text/plain\":f\"{dataset.upper()} {method}: {len(rows)} complete Validation records\"},raw=True)",
        "display({\"application/json\":payload,\"text/plain\":f\"{dataset.upper()} {method}: {len(rows)} complete {split_name} records\"},raw=True)",
        label,
    )
    src = replace_once(
        src,
        "return payload",
        "return payload\n\n\n"
        "def publish_validation(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n"
        "                       *, dataset, seed, shot_budget, version, expected_size):\n"
        "    return publish_split(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n"
        "                         dataset=dataset, seed=seed, shot_budget=shot_budget, version=version,\n"
        "                         expected_size=expected_size, split_name=\"validation\")\n\n\n"
        "def publish_test(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n"
        "                 *, dataset, seed, shot_budget, version, expected_size):\n"
        "    return publish_split(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n"
        "                         dataset=dataset, seed=seed, shot_budget=shot_budget, version=version,\n"
        "                         expected_size=expected_size, split_name=\"test\")",
        label,
    )
    if test_trigger not in src:
        src = src.rstrip() + "\n\n" + test_trigger.strip() + "\n"
    return src


SETFIT_INMEMORY_TEST_OLD = '''        summary = {
            "method": "setfit",
            "dataset": dataset,
            "shot_budget": budget,
            "shots": budget,
            "shot_tag": shot_tag,
            "sampling_mode": sampling_mode,
            "sampling_seed": seed,
            "training_seed": seed,
            "evaluation_split": evaluation_split,
            "final_test_authorized": evaluation_split == "test" and final_test is True,
            "validation_size": len(protocol["validation"]),
            "test_size": len(protocol["test"]),
            "train_size": len(train),
            "training_manifest_sha256": training_manifest_sha256,
            "evaluation_size": len(evaluation),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "error_count": len(errors),
            "validation_accuracy": accuracy if evaluation_split == "validation" else None,
            "validation_macro_f1": macro_f1 if evaluation_split == "validation" else None,
            "test_accuracy": accuracy if evaluation_split == "test" else None,
            "test_macro_f1": macro_f1 if evaluation_split == "test" else None,
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
            "trainable_parameter_pct": parameter_percent,
            "train_seconds": training_seconds,
            "prediction_seconds": prediction_seconds,
            "train_peak_allocated_mib": training_peak,
            "prediction_peak_allocated_mib": prediction_peak,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "training_settings": settings,
            "versions": VERSIONS,
            "protocol_meta": meta,
        }
        if evaluation_split == "test" and final_test is True:
            summary["diagnostics"] = save_final_test_diagnostics(
                predictions, class_names, run_tag, evaluation_split, final_test)
        summary["predictions"] = predictions
        summary["errors"] = errors

        scalar_fields = [
            "method", "dataset", "shot_budget", "sampling_mode",
            "sampling_seed", "training_seed", "evaluation_split",
            "train_size", "validation_size", "test_size", "evaluation_size",
            "validation_accuracy", "validation_macro_f1", "test_accuracy", "test_macro_f1",
            "accuracy", "macro_f1", "error_count", "trainable_parameters", "total_parameters",
            "trainable_parameter_pct", "train_seconds", "prediction_seconds",
            "train_peak_allocated_mib", "prediction_peak_allocated_mib", "gpu",
            "final_test_authorized",
        ]'''

SETFIT_INMEMORY_TEST_NEW = '''        test_accuracy = accuracy if evaluation_split == "test" else None
        test_macro_f1 = macro_f1 if evaluation_split == "test" else None
        test_prediction_seconds = prediction_seconds if evaluation_split == "test" else None
        test_prediction_peak = prediction_peak if evaluation_split == "test" else None
        test_error_count = len(errors) if evaluation_split == "test" else None
        test_predictions = predictions if evaluation_split == "test" else None
        test_diagnostics = None
        if evaluation_split == "test" and final_test is True:
            test_diagnostics = save_final_test_diagnostics(
                predictions, class_names, run_tag, evaluation_split, final_test)
        elif evaluation_split == "validation" and final_test is True:
            test_eval = protocol["test"]
            _, _, _, test_actual = encode_labels(protocol, train, test_eval)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t_started = time.perf_counter()
            t_pred = model.predict(test_eval["text"].tolist())
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            test_prediction_seconds = time.perf_counter() - t_started
            test_prediction_peak = (torch.cuda.max_memory_allocated() / 1024**2
                                    if torch.cuda.is_available() else None)
            t_pred = t_pred.detach().cpu().tolist() if isinstance(t_pred, torch.Tensor) else list(t_pred)
            t_pred_num = np.asarray(t_pred)
            if (not np.issubdtype(t_pred_num.dtype, np.number) or
                    not np.isfinite(t_pred_num).all() or
                    not np.equal(t_pred_num, np.floor(t_pred_num)).all()):
                raise ValueError("Test predictions must be finite integer class IDs")
            t_pred = t_pred_num.astype(np.int64)
            if len(t_pred) != len(test_eval) or np.any((t_pred < 0) | (t_pred >= n_classes)):
                raise ValueError("Test prediction count or class IDs invalid")
            test_accuracy = accuracy_score(test_actual, t_pred)
            test_macro_f1 = f1_score(test_actual, t_pred, average="macro", zero_division=0)
            t_actual_orig = [class_to_original[int(lbl)] for lbl in test_actual]
            t_pred_orig = [class_to_original[int(lbl)] for lbl in t_pred]
            test_predictions = test_eval[["source_id", "text", "text_sha256"]].copy().reset_index(drop=True)
            test_predictions["label"] = t_actual_orig
            test_predictions["predicted_label"] = t_pred_orig
            test_predictions["class_id"] = test_actual.astype(np.int64, copy=False)
            test_predictions["predicted_class_id"] = t_pred.astype(np.int64, copy=False)
            test_predictions["true_intent"] = test_predictions["label"].map(
                lambda lbl: id_to_name[lbl] if lbl in id_to_name else name_to_label.get(lbl))
            test_predictions["predicted_intent"] = test_predictions["predicted_label"].map(
                lambda lbl: id_to_name[lbl] if lbl in id_to_name else name_to_label.get(lbl))
            test_errors_df = test_predictions.loc[test_predictions["label"] != test_predictions["predicted_label"]]
            test_error_count = len(test_errors_df)
            test_diagnostics = save_final_test_diagnostics(
                test_predictions, class_names, run_tag, "test", True)
            print(f"Test accuracy: {test_accuracy:.4f}; macro-F1: {test_macro_f1:.4f}; errors: {test_error_count}")

        summary = {
            "method": "setfit",
            "dataset": dataset,
            "shot_budget": budget,
            "shots": budget,
            "shot_tag": shot_tag,
            "sampling_mode": sampling_mode,
            "sampling_seed": seed,
            "training_seed": seed,
            "evaluation_split": evaluation_split,
            "final_test_authorized": final_test is True,
            "validation_size": len(protocol["validation"]),
            "test_size": len(protocol["test"]),
            "train_size": len(train),
            "training_manifest_sha256": training_manifest_sha256,
            "evaluation_size": len(evaluation),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "error_count": len(errors),
            "validation_accuracy": accuracy if evaluation_split == "validation" else None,
            "validation_macro_f1": macro_f1 if evaluation_split == "validation" else None,
            "test_accuracy": test_accuracy,
            "test_macro_f1": test_macro_f1,
            "test_error_count": test_error_count,
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
            "trainable_parameter_pct": parameter_percent,
            "train_seconds": training_seconds,
            "prediction_seconds": prediction_seconds,
            "test_prediction_seconds": test_prediction_seconds,
            "train_peak_allocated_mib": training_peak,
            "prediction_peak_allocated_mib": prediction_peak,
            "test_prediction_peak_allocated_mib": test_prediction_peak,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "training_settings": settings,
            "versions": VERSIONS,
            "protocol_meta": meta,
        }
        if test_diagnostics is not None:
            summary["diagnostics"] = test_diagnostics
        summary["predictions"] = predictions
        if test_predictions is not None:
            summary["test_predictions"] = test_predictions
        summary["errors"] = errors

        scalar_fields = [
            "method", "dataset", "shot_budget", "sampling_mode",
            "sampling_seed", "training_seed", "evaluation_split",
            "train_size", "validation_size", "test_size", "evaluation_size",
            "validation_accuracy", "validation_macro_f1", "test_accuracy", "test_macro_f1",
            "accuracy", "macro_f1", "error_count", "trainable_parameters", "total_parameters",
            "trainable_parameter_pct", "train_seconds", "prediction_seconds",
            "test_prediction_seconds", "train_peak_allocated_mib", "prediction_peak_allocated_mib",
            "test_prediction_peak_allocated_mib", "gpu", "final_test_authorized",
        ]'''


SETFIT_TEST_TRIGGER = '''
if FINAL_TEST and "summary" in globals() and isinstance(summary, dict) and summary.get("test_predictions") is not None:
    trows = summary["test_predictions"]
    tframe = protocol["test"]
    test_prediction_record = publish_test(
        tframe, trows["source_id"], trows["class_id"], trows["predicted_class_id"], mapping,
        (summary["test_accuracy"], summary["test_macro_f1"]), "SetFit",
        dataset=DATASET, seed=SEED, shot_budget=SHOT_BUDGET,
        version=protocol["protocol_meta"]["protocol_version"],
        expected_size=3080 if DATASET.lower() == "banking77" else 4500,
    )
'''

FASTFIT_TEST_TRIGGER = '''
if FINAL_TEST and "test_result" in globals() and test_result is not None:
    trows = test_result["predictions"]
    tframe = protocol["test"]
    test_prediction_record = publish_test(
        tframe, trows["source_id"], trows["class_id"], trows["predicted_class_id"], mapping,
        (test_result["accuracy"], test_result["macro_f1"]), "FastFit",
        dataset=DATASET, seed=SEED, shot_budget=SHOT_BUDGET,
        version=protocol["protocol_meta"]["protocol_version"],
        expected_size=3080 if DATASET.lower() == "banking77" else 4500,
    )
'''


def peft_test_trigger(method_label: str) -> str:
    return f'''
if FINAL_TEST and "test_result" in globals() and test_result is not None:
    test_prediction_record = publish_test(
        test_frame, test_result["prediction_source_ids"], test_y, test_result["prediction_ids"], id_to_intent,
        (test_result["accuracy"], test_result["macro_f1"]), {method_label!r},
        dataset=DATASET, seed=SEED, shot_budget=SHOT_BUDGET,
        version=protocol["protocol_meta"]["protocol_version"],
        expected_size=3080 if DATASET.lower() == "banking77" else 4500,
    )
'''


def main():
    configs = [
        ("01_SetFit_banking77.ipynb", "cw1_setfit", 12, "setfit"),
        ("02_SetFit_clinc150.ipynb", "cw1_setfit", 12, "setfit"),
        ("03_FastFit_banking77.ipynb", "cw1_fastfit", 11, "fastfit"),
        ("04_FastFit_clinc150.ipynb", "cw1_fastfit", 10, "fastfit"),
        ("05_LoRA_banking77.ipynb", "NLP_CW1", 15, "LoRA"),
        ("06_LoRA_clinc150.ipynb", "NLP_CW1", 16, "LoRA"),
        ("07_PiSSA_banking77.ipynb", "NLP_CW1", 15, "PiSSA"),
        ("08_PiSSA_clinc150.ipynb", "NLP_CW1", 16, "PiSSA"),
        ("09_CEBC_banking77.ipynb", "NLP_CW1", None, "CEBC"),
        ("10_CEBC_clinc150.ipynb", "NLP_CW1", None, "CEBC"),
        ("11_RNML_banking77.ipynb", "NLP_CW1", None, "RNML"),
        ("12_RNML_clinc150.ipynb", "NLP_CW1", None, "RNML"),
    ]

    for fname, kernel_name, pub_idx, kind in configs:
        path = NB_DIR / fname
        nb = json.loads(path.read_text(encoding="utf-8"))

        # 1. Update kernelspec
        ks = nb.setdefault("metadata", {}).setdefault("kernelspec", {})
        ks["name"] = kernel_name
        ks["display_name"] = kernel_name
        ks["language"] = "python"

        # 2. Flip FINAL_TEST = True in C2 (and RUN_MODE = "reproduce" for 11/12)
        c2_src = get_source(nb["cells"][2])
        if "FINAL_TEST = False" in c2_src:
            c2_src = replace_once(c2_src, "FINAL_TEST = False", "FINAL_TEST = True", f"{fname}:C2")
        elif "FINAL_TEST = True" not in c2_src:
            raise ValueError(f"{fname}:C2 missing FINAL_TEST flag")
        if kind == "RNML":
            if 'RUN_MODE = "verify"' in c2_src:
                c2_src = replace_once(c2_src, 'RUN_MODE = "verify"', 'RUN_MODE = "reproduce"', f"{fname}:C2")
            elif 'RUN_MODE = "reproduce"' not in c2_src:
                raise ValueError(f"{fname}:C2 missing RUN_MODE")
        if kind == "setfit" and 'final_test_authorized": evaluation_split == "test" and final_test is True' in c2_src:
            c2_src = replace_once(c2_src, SETFIT_INMEMORY_TEST_OLD, SETFIT_INMEMORY_TEST_NEW, f"{fname}:C2")
        set_source(nb["cells"][2], c2_src)

        # 3. Refactor publish cell for 01-08 to also publish Official Test JSON payload
        if pub_idx is not None:
            pub_src = get_source(nb["cells"][pub_idx])
            if kind == "setfit":
                trig = SETFIT_TEST_TRIGGER
            elif kind == "fastfit":
                trig = FASTFIT_TEST_TRIGGER
            else:
                trig = peft_test_trigger(kind)
            pub_src = refactor_publish_cell(pub_src, f"{fname}:C{pub_idx}", trig)
            set_source(nb["cells"][pub_idx], pub_src)

        # Save atomically
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    # Full verification pass: nbformat.validate + AST compile + switch verification
    for fname, kernel_name, _, kind in configs:
        path = NB_DIR / fname
        nb_obj = nbformat.read(path, as_version=4)
        nbformat.validate(nb_obj)
        assert nb_obj["metadata"]["kernelspec"]["name"] == kernel_name
        for idx, cell in enumerate(nb_obj["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=f"{fname}:C{idx}")
        c2_src = "".join(nb_obj["cells"][2]["source"])
        assert "FINAL_TEST = True" in c2_src, f"{fname}: FINAL_TEST not True"
        if kind == "RNML":
            assert 'RUN_MODE = "reproduce"' in c2_src, f"{fname}: RUN_MODE not reproduce"
        print(f"VERIFIED {fname}: kernel={kernel_name}, FINAL_TEST=True, AST/nbformat PASS")


if __name__ == "__main__":
    main()
