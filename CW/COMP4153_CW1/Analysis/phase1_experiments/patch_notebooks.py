"""Safely patch notebooks 01-12 source cells while preserving all saved cell outputs."""

import hashlib
import json
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "CW" / "COMP4153_CW1" / "notebooks"


def load_nb(name):
    path = NB_DIR / name
    nb = nbformat.read(str(path), as_version=4)
    return path, nb


def save_nb(path, nb):
    nbformat.validate(nb)
    nbformat.write(nb, str(path))


def replace_once(src, old, new, label):
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected 1 occurrence of target, found {count}.\nTarget:\n{old}")
    return src.replace(old, new)


def patch_setfit():
    for name in ("01_SetFit_banking77.ipynb", "02_SetFit_clinc150.ipynb"):
        path, nb = load_nb(name)
        # Cell 0
        c0 = nb.cells[0].source
        c0 = replace_once(
            c0,
            "**Environment.** Use the py3 Jupyter kernel.",
            "**Environment.** Use the cw1_setfit Jupyter kernel (Python 3.11, SetFit 1.2.0).",
            f"{name} C0 env",
        )
        if "**References.**" not in c0:
            c0 = c0.rstrip() + (
                "\n\n**References.** [Tunstall et al., SetFit (2022)](https://arxiv.org/abs/2209.11055)"
                " · [Hugging Face SetFit](https://github.com/huggingface/setfit)"
                " · [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)"
            )
        nb.cells[0].source = c0

        # Cell 2: parameter counts in run_experiment
        c2 = nb.cells[2].source
        if '"trainable_parameters":' not in c2:
            c2 = replace_once(
                c2,
                '        training_peak = (torch.cuda.max_memory_allocated() / 1024**2\n'
                '                         if torch.cuda.is_available() else None)',
                '        training_peak = (torch.cuda.max_memory_allocated() / 1024**2\n'
                '                         if torch.cuda.is_available() else None)\n'
                '        body_total = sum(p.numel() for p in model.model_body.parameters())\n'
                '        body_trainable = sum(p.numel() for p in model.model_body.parameters() if p.requires_grad)\n'
                '        head_params = (int(model.model_head.coef_.size + model.model_head.intercept_.size)\n'
                '                       if hasattr(model.model_head, "coef_") else 0)\n'
                '        trainable_parameters = body_trainable + head_params\n'
                '        total_parameters = body_total + head_params\n'
                '        parameter_percent = 100.0 * trainable_parameters / total_parameters\n'
                '        print(f"Trainable parameters: {trainable_parameters:,} / {total_parameters:,} ({parameter_percent:.4f}%)")',
                f"{name} C2 params calc",
            )
            c2 = replace_once(
                c2,
                '            "train_seconds": training_seconds,\n'
                '            "prediction_seconds": prediction_seconds,',
                '            "trainable_parameters": trainable_parameters,\n'
                '            "total_parameters": total_parameters,\n'
                '            "trainable_parameter_pct": parameter_percent,\n'
                '            "train_seconds": training_seconds,\n'
                '            "prediction_seconds": prediction_seconds,',
                f"{name} C2 summary params",
            )
            c2 = replace_once(
                c2,
                '            "accuracy", "macro_f1", "error_count", "train_seconds", "prediction_seconds",',
                '            "accuracy", "macro_f1", "error_count", "trainable_parameters", "total_parameters",\n'
                '            "trainable_parameter_pct", "train_seconds", "prediction_seconds",',
                f"{name} C2 scalar_fields",
            )
        nb.cells[2].source = c2
        save_nb(path, nb)
        print(f"Patched {name}")


def patch_fastfit():
    for name in ("03_FastFit_banking77.ipynb", "04_FastFit_clinc150.ipynb"):
        path, nb = load_nb(name)
        c0 = nb.cells[0].source
        c0 = replace_once(
            c0,
            "**Environment.** Use the NLP_CW1 Jupyter kernel.",
            "**Environment.** Use the cw1_fastfit Jupyter kernel (Python 3.11, FastFit 1.2.1).",
            f"{name} C0 env",
        )
        c0 = replace_once(
            c0,
            "Yehudai 和 Bandel，NAACL 2024",
            "Yehudai and Bandel, NAACL 2024",
            f"{name} C0 refs",
        )
        nb.cells[0].source = c0

        c6 = nb.cells[6].source
        if '"trainable_parameters":' not in c6:
            c6 = replace_once(
                c6,
                '        resource = {\n'
                '            "train_seconds": time.perf_counter() - started,\n'
                '            "train_peak_allocated_mib": peak_memory(),\n'
                '        }',
                '        trainable_parameters = sum(p.numel() for p in runner.model.parameters() if p.requires_grad)\n'
                '        total_parameters = sum(p.numel() for p in runner.model.parameters())\n'
                '        trainable_parameter_pct = 100.0 * trainable_parameters / total_parameters\n'
                '        print(f"Trainable parameters: {trainable_parameters:,} / {total_parameters:,} ({trainable_parameter_pct:.4f}%)")\n'
                '        resource = {\n'
                '            "train_seconds": time.perf_counter() - started,\n'
                '            "train_peak_allocated_mib": peak_memory(),\n'
                '        }\n'
                '        settings["trainable_parameters"] = trainable_parameters\n'
                '        settings["total_parameters"] = total_parameters\n'
                '        settings["trainable_parameter_pct"] = trainable_parameter_pct',
                f"{name} C6 params",
            )
        nb.cells[6].source = c6

        c8 = nb.cells[8].source
        if '"trainable_parameters":' not in c8:
            c8 = replace_once(
                c8,
                '    gpu=GPU_NAME,cuda_available=torch.cuda.is_available(),training_settings=training_settings,',
                '    trainable_parameters=training_settings["trainable_parameters"],\n'
                '    total_parameters=training_settings["total_parameters"],\n'
                '    trainable_parameter_pct=training_settings["trainable_parameter_pct"],\n'
                '    gpu=GPU_NAME,cuda_available=torch.cuda.is_available(),training_settings=training_settings,',
                f"{name} C8 metrics params",
            )
        nb.cells[8].source = c8
        save_nb(path, nb)
        print(f"Patched {name}")


def patch_pissa_08():
    name = "08_PiSSA_clinc150.ipynb"
    path, nb = load_nb(name)
    c0 = nb.cells[0].source
    if "**References.**" not in c0:
        c0 = c0.rstrip() + (
            "\n\n**References.** [PiSSA (NeurIPS 2024)](https://arxiv.org/abs/2404.02948)"
            " · [Hugging Face PEFT 0.13.2](https://github.com/huggingface/peft/tree/v0.13.2)"
        )
    nb.cells[0].source = c0
    save_nb(path, nb)
    print(f"Patched {name}")


def patch_cebc():
    for name in ("09_CEBC_banking77.ipynb", "10_CEBC_clinc150.ipynb"):
        path, nb = load_nb(name)
        # C7: unlock FINAL_TEST while keeping Pool-only assertions intact
        c7 = nb.cells[7].source
        c7 = replace_once(
            c7,
            'if FINAL_TEST:\n    raise ValueError("This notebook evaluates Validation only. Set FINAL_TEST=False.")',
            'if not isinstance(FINAL_TEST, bool):\n    raise TypeError("FINAL_TEST must be a boolean.")',
            f"{name} C7 unlock",
        )
        nb.cells[7].source = c7

        # C22: add read-only Official Test evaluation using the same Pool-only support_bank
        c22 = nb.cells[22].source
        if "CEBC Official Test" not in c22:
            c22 = replace_once(
                c22,
                '    per_class, confusion, validation_predictions = display_validation(result, support_bank, validation_history)\n'
                '    display_learning_curves(episode_history, validation_history)',
                '    per_class, confusion, validation_predictions = display_validation(result, support_bank, validation_history)\n'
                '    display_learning_curves(episode_history, validation_history)\n\n'
                '    test_result = None\n'
                '    test_y = None\n'
                '    test_frame_eval = None\n'
                '    if FINAL_TEST:\n'
                '        test_frame_eval = protocol["test"].reset_index(drop=True)\n'
                '        verify_disjoint(pool, test_frame_eval, "pool", "test")\n'
                '        verify_disjoint(validation, test_frame_eval, "validation", "test")\n'
                '        test_y = test_frame_eval["label"].map(original_to_class).to_numpy(dtype=np.int64)\n'
                '        assert set(test_y) == set(id_to_intent), "Test labels differ from frozen Pool label map"\n'
                '        test_result = timed_prediction(model, tokenizer, test_frame_eval["text"].tolist(), support_bank,\n'
                '                                       pair_batch_size=evaluated_batch_size, reference=fallback_to_reference)\n'
                '        test_metrics = validation_metrics(test_result, test_y, training_summary["optimizer_steps"])\n'
                '        test_summary = {\n'
                '            "evaluation_split": "test",\n'
                '            "test_accuracy": test_metrics["validation_accuracy"],\n'
                '            "test_macro_f1": test_metrics["validation_macro_f1"],\n'
                '            "test_prediction_seconds": test_result["prediction_seconds"],\n'
                '            "test_prediction_peak_mib": test_result["prediction_peak_mib"],\n'
                '            "test_pairs_per_second": test_result["pair_count"] / test_result["prediction_seconds"],\n'
                '        }\n'
                '        display(pd.Series(test_summary, name="CEBC Official Test"))',
                f"{name} C22 test branch",
            )
            c22 = replace_once(
                c22,
                'if RUN_FORMAL_EXPERIMENT:',
                'test_result = None\ntest_y = None\ntest_frame_eval = None\nif RUN_FORMAL_EXPERIMENT:',
                f"{name} C22 init test_result",
            )
        nb.cells[22].source = c22

        # C24: add publish_test helper & branch when FINAL_TEST=True
        c24 = nb.cells[24].source
        if "def publish_test" not in c24:
            c24 = replace_once(
                c24,
                'def publish_validation(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n'
                '                       *, dataset, seed, shot_budget, version, expected_size):',
                'def publish_split(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n'
                '                  *, dataset, seed, shot_budget, version, expected_size, split_name="validation"):\n'
                '    frame = frame.reset_index(drop=True)\n'
                '    mapping = {int(k): str(v) for k, v in mapping.items()}\n'
                '    true, pred = np.asarray(true_ids), np.asarray(predicted_ids)\n'
                '    canonical_ids = frame["source_id"].tolist()\n'
                '    if len(frame) != expected_size or not frame["source_id"].is_unique or list(source_ids) != canonical_ids:\n'
                '        raise ValueError(f"{dataset}/{method}: {split_name} Source ID order, uniqueness or row count differs.")\n'
                '    if true.shape != (expected_size,) or pred.shape != true.shape or not all(\n'
                '        np.issubdtype(x.dtype, np.integer) for x in (true, pred)\n'
                '    ):\n'
                '        raise ValueError(f"{dataset}/{method}: Invalid {split_name} label arrays {true.shape}, {pred.shape}.")\n'
                '    ids = sorted(mapping)\n'
                '    if ids != list(range(len(ids))) or len(set(mapping.values())) != len(mapping) or set(true) != set(ids) or not set(pred).issubset(ids):\n'
                '        raise ValueError(f"{dataset}/{method}: {split_name} class IDs or intent mapping differ.")\n'
                '    true_intents = [mapping[i] for i in true]\n'
                '    raw_labels = sorted(protocol["pool"]["label"].unique().tolist())\n'
                '    names = protocol["protocol_meta"]["id_to_name"]\n'
                '    expected_names = {i: (str(label) if dataset.lower() == "clinc150" else names[label])\n'
                '                      for i, label in enumerate(raw_labels)}\n'
                '    expected_true = frame["label"].map({label: i for i, label in enumerate(raw_labels)})\n'
                '    if mapping != expected_names or expected_true.isna().any() or not np.array_equal(true, expected_true):\n'
                '        raise ValueError(f"{dataset}/{method}: encoded {split_name} labels or intent names differ from protocol.")\n'
                '    if len(mapping) != (77 if dataset.upper() == "BANKING77" else 150):\n'
                '        raise ValueError(f"{dataset}/{method}: Unexpected number of classes.")\n'
                '    if not np.allclose([accuracy_score(true, pred), f1_score(true, pred, labels=ids, average="macro", zero_division=0)],\n'
                '                       expected, rtol=0, atol=1e-10):\n'
                '        raise ValueError(f"{dataset}/{method}: records do not reproduce the {split_name} metrics.")\n'
                '    rows = pd.DataFrame(dict(source_id=canonical_ids, true_class_id=true, predicted_class_id=pred,\n'
                '        true_intent=true_intents, predicted_intent=[mapping[i] for i in pred], correct=true == pred,\n'
                '        text_sha256=frame["text_sha256"]))\n'
                '    metrics = dict(accuracy=float(expected[0]), macro_f1=float(expected[1]))\n'
                '    metadata = dict(dataset=dataset.upper(), method=method, seed=int(seed), shot_budget=shot_budget,\n'
                '                    split=split_name, protocol_version=version, num_samples=len(rows), **metrics)\n'
                '    payload = dict(metadata=metadata, records=rows.to_dict("records"))\n'
                '    display({"application/json": payload, "text/plain": f"{dataset.upper()} {method}: {len(rows)} complete {split_name} records"}, raw=True)\n'
                '    p, r, f, s = precision_recall_fscore_support(true, pred, labels=ids, zero_division=0)\n'
                '    display(pd.DataFrame(dict(class_id=ids, intent=[mapping[i] for i in ids], precision=p, recall=r,\n'
                '                              f1=f, support=s)).sort_values(["f1", "class_id"]))\n'
                '    matrix = pd.DataFrame(confusion_matrix(true, pred, labels=ids), index=list(mapping[i] for i in ids),\n'
                '                          columns=list(mapping[i] for i in ids))\n'
                '    errors = rows.loc[~rows["correct"]].copy()\n'
                '    errors["text"] = frame.loc[errors.index, "text"]\n'
                '    pairs = (errors.groupby(["true_intent", "predicted_intent"]).size().rename("count")\n'
                '             .reset_index().sort_values(["count", "true_intent", "predicted_intent"], ascending=[False, True, True]))\n'
                '    pairs["reverse_count"] = [int(matrix.at[b, a]) for a, b in zip(pairs.true_intent, pairs.predicted_intent)]\n'
                '    display(pairs.head(12))\n'
                '    both = pairs.loc[pairs["reverse_count"].gt(0) & pairs["true_intent"].lt(pairs["predicted_intent"])].copy()\n'
                '    both["total_both_directions"] = both["count"] + both["reverse_count"]\n'
                '    display(both.sort_values("total_both_directions", ascending=False).head(12))\n'
                '    display(errors.merge(pairs.head(10)[["true_intent", "predicted_intent"]], sort=False)\n'
                '            .groupby(["true_intent", "predicted_intent"], sort=False).head(2)\n'
                '            [["source_id", "text", "true_intent", "predicted_intent"]])\n'
                '    return payload\n\n\n'
                'def publish_test(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n'
                '                 *, dataset, seed, shot_budget, version, expected_size):\n'
                '    return publish_split(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n'
                '                         dataset=dataset, seed=seed, shot_budget=shot_budget, version=version,\n'
                '                         expected_size=expected_size, split_name="test")\n\n\n'
                'def publish_validation(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n'
                '                       *, dataset, seed, shot_budget, version, expected_size):',
                f"{name} C24 publish_test def",
            )
            c24 = replace_once(
                c24,
                'else:\n    print("PREDICTIONS_NOT_RECOVERABLE in this kernel. Run the existing Validation experiment first.")',
                'else:\n    print("PREDICTIONS_NOT_RECOVERABLE in this kernel. Run the existing Validation experiment first.")\n\n'
                'if FINAL_TEST and "test_result" in globals() and test_result is not None:\n'
                '    test_prediction_record = publish_test(\n'
                '        test_frame_eval, test_frame_eval["source_id"].tolist(), test_y, test_result["predictions"],\n'
                '        id_to_intent, (test_summary["test_accuracy"], test_summary["test_macro_f1"]), "CEBC",\n'
                '        dataset=DATASET, seed=SEED, shot_budget=SHOT_BUDGET,\n'
                '        version=protocol["protocol_meta"]["protocol_version"],\n'
                '        expected_size=3080 if DATASET.lower() == "banking77" else 4500,\n'
                '    )',
                f"{name} C24 publish_test call",
            )
        nb.cells[24].source = c24
        save_nb(path, nb)
        print(f"Patched {name}")


def patch_rnml():
    for name in ("11_RNML_banking77.ipynb", "12_RNML_clinc150.ipynb"):
        path, nb = load_nb(name)
        # C2: unlock FINAL_TEST
        c2 = nb.cells[2].source
        c2 = replace_once(
            c2,
            'if FINAL_TEST or SHOT_BUDGET is not None:\n'
            '    raise ValueError("This notebook uses the frozen full Training Pool and Validation.")',
            'if not isinstance(FINAL_TEST, bool):\n'
            '    raise TypeError("FINAL_TEST must be a boolean.")\n'
            'if SHOT_BUDGET is not None:\n'
            '    raise ValueError("This notebook uses the frozen full Training Pool.")',
            f"{name} C2 unlock",
        )
        nb.cells[2].source = c2

        # C6: authorize evaluate_model(..., "test") only when FINAL_TEST is True
        c6 = nb.cells[6].source
        c6 = replace_once(
            c6,
            'def evaluate_model(model, dataset, frame, label_ids, split):\n'
            '    if split not in {"validation", "pool_oof"}:\n'
            '        raise ValueError(f"Evaluation split is not authorized: {split}")',
            'def evaluate_model(model, dataset, frame, label_ids, split):\n'
            '    if split not in {"validation", "pool_oof", "test"}:\n'
            '        raise ValueError(f"Evaluation split is not authorized: {split}")\n'
            '    if split == "test" and FINAL_TEST is not True:\n'
            '        raise ValueError("Test evaluation requires FINAL_TEST=True.")',
            f"{name} C6 evaluate_model",
        )
        nb.cells[6].source = c6

        # C8: remove FINAL_TEST block on OOF folds (Pool-only)
        c8 = nb.cells[8].source
        c8 = replace_once(
            c8,
            'if RUN_MODE != "reproduce" or FINAL_TEST or SHOT_BUDGET is not None or DEVICE.type != "cuda":',
            'if RUN_MODE != "reproduce" or SHOT_BUDGET is not None or DEVICE.type != "cuda":',
            f"{name} C8 run_oof_fold",
        )
        nb.cells[8].source = c8

        # C12: add Test publishing, verification, and side-channel storage SAVED_TEST_RECORDS
        c12 = nb.cells[12].source
        if "def publish_test" not in c12:
            c12 = replace_once(
                c12,
                'def restore_reproduction(outputs, folds, graphs):\n'
                '    oof_records, formal_records = [], []\n'
                '    for output in outputs:\n'
                '        payload = output["data"]["application/json"]\n'
                '        identity = output["metadata"]["rnml_identity"]\n'
                '        if payload.get("schema") == OOF_SCHEMA:\n'
                '            oof_records.append((identity["fold"], payload))\n'
                '        else:\n'
                '            formal_records.append(((identity["variant"], identity["train_seed"]), payload))\n'
                '    return index_records(oof_records, formal_records, folds, graphs)',
                'SAVED_TEST_RECORDS = {}\n\n\n'
                'def publish_test(frame, source_ids, true_ids, predicted_ids, mapping, expected, method,\n'
                '                 *, dataset, seed, shot_budget, version, expected_size, configuration):\n'
                '    frame = frame.reset_index(drop=True)\n'
                '    mapping = {int(k): str(v) for k, v in mapping.items()}\n'
                '    true, pred = np.asarray(true_ids), np.asarray(predicted_ids)\n'
                '    canonical_ids = frame["source_id"].tolist()\n'
                '    if len(frame) != expected_size or not frame["source_id"].is_unique or list(source_ids) != canonical_ids:\n'
                '        raise ValueError(f"{dataset}/{method}: Test Source ID order, uniqueness or row count differs.")\n'
                '    if true.shape != (expected_size,) or pred.shape != true.shape or not all(\n'
                '        np.issubdtype(x.dtype, np.integer) for x in (true, pred)\n'
                '    ):\n'
                '        raise ValueError(f"{dataset}/{method}: Invalid Test label arrays {true.shape}, {pred.shape}.")\n'
                '    ids = sorted(mapping)\n'
                '    if ids != list(range(len(ids))) or len(set(mapping.values())) != len(mapping) or set(true) != set(ids) or not set(pred).issubset(ids):\n'
                '        raise ValueError(f"{dataset}/{method}: Test class IDs or intent mapping differ.")\n'
                '    true_intents = [mapping[i] for i in true]\n'
                '    raw_labels = sorted(protocol["pool"]["label"].unique().tolist())\n'
                '    names = protocol["protocol_meta"]["id_to_name"]\n'
                '    expected_names = {i: (str(label) if dataset.lower() == "clinc150" else names[label])\n'
                '                      for i, label in enumerate(raw_labels)}\n'
                '    expected_true = frame["label"].map({label: i for i, label in enumerate(raw_labels)})\n'
                '    if mapping != expected_names or expected_true.isna().any() or not np.array_equal(true, expected_true):\n'
                '        raise ValueError(f"{dataset}/{method}: encoded Test labels or intent names differ from protocol.")\n'
                '    if len(mapping) != EXPECTED_CLASSES:\n'
                '        raise ValueError(f"{dataset}/{method}: Unexpected number of classes.")\n'
                '    if not np.allclose([accuracy_score(true, pred), f1_score(true, pred, labels=ids, average="macro", zero_division=0)],\n'
                '                       expected, rtol=0, atol=1e-10):\n'
                '        raise ValueError(f"{dataset}/{method}: records do not reproduce Test metrics.")\n'
                '    rows = pd.DataFrame(dict(source_id=canonical_ids, true_class_id=true, predicted_class_id=pred,\n'
                '        true_intent=true_intents, predicted_intent=[mapping[i] for i in pred], correct=true == pred,\n'
                '        text_sha256=frame["text_sha256"]))\n'
                '    metrics = dict(accuracy=float(expected[0]), macro_f1=float(expected[1]))\n'
                '    metadata = dict(dataset=dataset.upper(), method=method, seed=int(seed), shot_budget=shot_budget,\n'
                '                    split="test", protocol_version=version, num_samples=len(rows), **metrics)\n'
                '    if configuration is not None:\n'
                '        metadata["configuration"] = configuration\n'
                '    return dict(metadata=metadata, records=rows.to_dict("records"))\n\n\n'
                'def verify_test_record(payload):\n'
                '    meta = payload["metadata"]\n'
                '    if str(meta.get("split", "")).lower() != "test":\n'
                '        raise ValueError(f"Expected test payload, got {meta.get(\'split\')!r}.")\n'
                '    config = meta["configuration"]\n'
                '    key = config["variant"], config["train_seed"]\n'
                '    if key not in EXPERIMENT_PLAN:\n'
                '        raise ValueError(f"Unrecognised Test key {key}.")\n'
                '    rows = pd.DataFrame(payload["records"])\n'
                '    tf = protocol["test"].reset_index(drop=True)\n'
                '    if len(rows) != EXPECTED_SIZES[2] or rows["source_id"].tolist() != tf["source_id"].tolist():\n'
                '        raise ValueError(f"{key}: Test Source IDs or row count differ.")\n'
                '    if rows["text_sha256"].tolist() != tf["text_sha256"].tolist():\n'
                '        raise ValueError(f"{key}: Test text hashes differ.")\n'
                '    measured = _rnml_metrics(rows)\n'
                '    if not np.allclose([meta["accuracy"], meta["macro_f1"]], [measured["accuracy"], measured["macro_f1"]], atol=1e-10, rtol=0):\n'
                '        raise ValueError(f"{key}: Test metrics disagree with predictions.")\n'
                '    return key\n\n\n'
                'def emit_test(key, payload, source=None):\n'
                '    config = payload["metadata"]["configuration"]\n'
                '    identity = dict(split="test", variant=key[0], original_variant=config["variant"],\n'
                '                    protocol_seed=config["protocol_seed"], graph_seed=config["graph_seed"],\n'
                '                    train_seed=config["train_seed"],\n'
                '                    oof_train_seed=OOF_TRAIN_SEED if key[0] in TASK_VARIANTS else None)\n'
                '    publish_record(payload, f"Official Test {key[0]}, training seed {key[1]}", identity, source)\n\n\n'
                'def restore_reproduction(outputs, folds, graphs):\n'
                '    SAVED_TEST_RECORDS.clear()\n'
                '    oof_records, formal_records = [], []\n'
                '    for output in outputs:\n'
                '        payload = output["data"]["application/json"]\n'
                '        identity = output["metadata"]["rnml_identity"]\n'
                '        if payload.get("schema") == OOF_SCHEMA:\n'
                '            oof_records.append((identity["fold"], payload))\n'
                '        elif identity.get("split") == "test" or str(payload.get("metadata", {}).get("split", "")).lower() == "test":\n'
                '            tkey = verify_test_record(payload)\n'
                '            SAVED_TEST_RECORDS[tkey] = payload\n'
                '        else:\n'
                '            formal_records.append(((identity["variant"], identity["train_seed"]), payload))\n'
                '    return index_records(oof_records, formal_records, folds, graphs)',
                f"{name} C12 test helpers",
            )
        nb.cells[12].source = c12

        # C18: run_validation_fit & reproduce handle FINAL_TEST=True cleanly
        c18 = nb.cells[18].source
        if "emit_test" not in c18:
            c18 = replace_once(
                c18,
                '        return publish_validation(\n'
                '            val_frame, evaluation["prediction_source_ids"], val_y, predictions, id_to_intent,\n'
                '            (evaluation["accuracy"], evaluation["macro_f1"]), config["method"], dataset=DATASET,\n'
                '            seed=PROTOCOL_SEED, shot_budget=SHOT_BUDGET, version=config["protocol_version"],\n'
                '            expected_size=EXPECTED_SIZES[1], configuration=config,\n'
                '        )',
                '        if FINAL_TEST:\n'
                '            test_frame_eval = protocol["test"].reset_index(drop=True)\n'
                '            verify_disjoint(train_frame, test_frame_eval, "pool", "test")\n'
                '            verify_disjoint(val_frame, test_frame_eval, "validation", "test")\n'
                '            test_y_eval = test_frame_eval["label"].map(original_to_class).to_numpy(dtype=np.int64)\n'
                '            test_eval = evaluate_model(model, df_to_hf_dataset(test_frame_eval, tokenizer, test_y_eval),\n'
                '                                       test_frame_eval, test_y_eval, "test")\n'
                '            test_preds = np.asarray(test_eval["prediction_ids"])\n'
                '            test_cfg = dict(config)\n'
                '            test_cfg["variant"] = variant\n'
                '            test_cfg["evaluation_split"] = "test"\n'
                '            test_cfg["test_runtime"] = {\n'
                '                "test_prediction_seconds": test_eval["prediction_seconds"],\n'
                '                "test_prediction_peak_allocated_mib": test_eval["prediction_peak_allocated_mib"],\n'
                '            }\n'
                '            test_cfg["target_metrics"] = tfidf_metrics(test_y_eval, test_preds, graphs[0])\n'
                '            if task_graph is not None:\n'
                '                test_cfg["task_target_metrics"] = task_neighbor_metrics(test_y_eval, test_preds, task_graph)\n'
                '            SAVED_TEST_RECORDS[(variant, seed)] = publish_test(\n'
                '                test_frame_eval, test_eval["prediction_source_ids"], test_y_eval, test_preds, id_to_intent,\n'
                '                (test_eval["accuracy"], test_eval["macro_f1"]), config["method"], dataset=DATASET,\n'
                '                seed=PROTOCOL_SEED, shot_budget=SHOT_BUDGET, version=config["protocol_version"],\n'
                '                expected_size=EXPECTED_SIZES[2], configuration=test_cfg,\n'
                '            )\n'
                '        return publish_validation(\n'
                '            val_frame, evaluation["prediction_source_ids"], val_y, predictions, id_to_intent,\n'
                '            (evaluation["accuracy"], evaluation["macro_f1"]), config["method"], dataset=DATASET,\n'
                '            seed=PROTOCOL_SEED, shot_budget=SHOT_BUDGET, version=config["protocol_version"],\n'
                '            expected_size=EXPECTED_SIZES[1], configuration=config,\n'
                '        )',
                f"{name} C18 test eval",
            )
            c18 = replace_once(
                c18,
                'def pending_jobs(saved_oof, saved_validation):\n'
                '    return [(fold, None) for fold in range(OOF_FOLDS_COUNT) if fold not in saved_oof] + [\n'
                '        (None, key) for key in EXPERIMENT_PLAN if key not in saved_validation\n'
                '    ]',
                'def pending_jobs(saved_oof, saved_validation):\n'
                '    return [(fold, None) for fold in range(OOF_FOLDS_COUNT) if fold not in saved_oof] + [\n'
                '        (None, key) for key in EXPERIMENT_PLAN\n'
                '        if key not in saved_validation or (FINAL_TEST and key not in SAVED_TEST_RECORDS)\n'
                '    ]',
                f"{name} C18 pending_jobs",
            )
            c18 = replace_once(
                c18,
                '    for key, record in sorted(saved_validation.items()):\n'
                '        emit_validation(key, record)',
                '    for key, record in sorted(saved_validation.items()):\n'
                '        emit_validation(key, record)\n'
                '    for key, record in sorted(SAVED_TEST_RECORDS.items()):\n'
                '        emit_test(key, record)',
                f"{name} C18 emit existing test",
            )
            c18 = replace_once(
                c18,
                '                print(f"Training {key[0]} with seed {key[1]}", flush=True)\n'
                '                record = run_validation_fit(*key, graphs, task_graph, tokenizer)\n'
                '                if verify_formal_record(record, graphs, task_graph) != key:\n'
                '                    raise ValueError("The reproduced Validation record has the wrong key.")\n'
                '                saved_validation[key] = record\n'
                '                emit_validation(key, record)',
                '                print(f"Training {key[0]} with seed {key[1]}", flush=True)\n'
                '                already_has_val = key in saved_validation\n'
                '                record = run_validation_fit(*key, graphs, task_graph, tokenizer)\n'
                '                if verify_formal_record(record, graphs, task_graph) != key:\n'
                '                    raise ValueError("The reproduced Validation record has the wrong key.")\n'
                '                if not already_has_val:\n'
                '                    saved_validation[key] = record\n'
                '                    emit_validation(key, record)\n'
                '                if FINAL_TEST and key in SAVED_TEST_RECORDS:\n'
                '                    verify_test_record(SAVED_TEST_RECORDS[key])\n'
                '                    emit_test(key, SAVED_TEST_RECORDS[key])',
                f"{name} C18 emit new test",
            )
        nb.cells[18].source = c18

        # C20: 10,000 bootstrap draws, joint 39-test Holm check, and Official Test summary block
        c20 = nb.cells[20].source
        c20 = replace_once(
            c20,
            '"RNML v2": (V2_CORE, 2_000)}',
            '"RNML v2": (V2_CORE, 10_000)}',
            f"{name} C20 COMPARISON_FAMILIES",
        )
        c20 = replace_once(
            c20,
            '        for _ in range(2000):',
            '        for _ in range(10_000):',
            f"{name} C20 factorial_analysis",
        )
        if "joint_holm_p" not in c20:
            c20 = replace_once(
                c20,
                '        print(f"{family} | {len(family_rows)} tests in one Holm family | {draws:,} matched bootstrap draws")\n'
                '        display(pd.DataFrame(family_rows).drop(columns="family").round(5))\n'
                '    return pd.DataFrame(all_pairs), pd.DataFrame(transitions), pd.DataFrame(per_class)',
                '        print(f"{family} | {len(family_rows)} tests in one Holm family | {draws:,} matched bootstrap draws")\n'
                '        display(pd.DataFrame(family_rows).drop(columns="family").round(5))\n'
                '    joint_holm = holm_adjust([row["mcnemar_p"] for row in all_pairs])\n'
                '    for row, jp in zip(all_pairs, joint_holm):\n'
                '        row["joint_holm_p"] = jp\n'
                '    print(f"Joint Holm robustness check across all {len(all_pairs)} tests: min joint_holm_p = {min(joint_holm):.5f}")\n'
                '    return pd.DataFrame(all_pairs), pd.DataFrame(transitions), pd.DataFrame(per_class)',
                f"{name} C20 joint holm",
            )
        if "OFFICIAL TEST SUMMARY" not in c20:
            c20 = c20.rstrip() + (
                '\n\nif FINAL_TEST and set(SAVED_TEST_RECORDS) == set(EXPERIMENT_PLAN):\n'
                '    print("\\n=== OFFICIAL TEST SUMMARY (STRICTLY ONE-SHOT HELD-OUT EVALUATION) ===")\n'
                '    test_frame_stat = protocol["test"].reset_index(drop=True)\n'
                '    test_y_stat = test_frame_stat["label"].map(original_to_class).to_numpy(dtype=np.int64)\n'
                '    test_preds_map = prediction_arrays(SAVED_TEST_RECORDS)\n'
                '    test_rows = []\n'
                '    for variant in METHOD_NAMES:\n'
                '        accs, f1s = [], []\n'
                '        for seed in TRAIN_SEEDS:\n'
                '            p = test_preds_map[variant, seed]\n'
                '            accs.append(100.0 * accuracy_score(test_y_stat, p))\n'
                '            f1s.append(100.0 * f1_score(test_y_stat, p, labels=range(EXPECTED_CLASSES), average="macro", zero_division=0))\n'
                '        test_rows.append(dict(variant=variant, test_acc_mean=np.mean(accs), test_acc_sd=np.std(accs, ddof=1),\n'
                '                              test_f1_mean=np.mean(f1s), test_f1_sd=np.std(f1s, ddof=1)))\n'
                '    display(pd.DataFrame(test_rows).round(4))\n'
            )
        nb.cells[20].source = c20
        save_nb(path, nb)
        print(f"Patched {name}")


if __name__ == "__main__":
    patch_setfit()
    patch_fastfit()
    patch_pissa_08()
    patch_cebc()
    patch_rnml()
    print("ALL NOTEBOOK PATCHES APPLIED SUCCESSFULLY.")
