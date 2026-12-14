"""Unit tests for Step 2: notebook validation, C0/param fixes, FINAL_TEST=True unlock, and 10,000 bootstrap."""

import ast
import glob
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import nbformat
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "CW" / "COMP4153_CW1" / "notebooks"


def test_all_12_syntax_and_defaults():
    paths = sorted(NB_DIR.glob("*.ipynb"))
    assert len(paths) == 12, f"Expected 12 notebooks, found {len(paths)}"
    for path in paths:
        nb = nbformat.read(str(path), as_version=4)
        nbformat.validate(nb)
        for ci, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                ast.parse(cell.source, filename=f"{path.name}:C{ci}")
        full_src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        assert "FINAL_TEST = False" in full_src, f"{path.name}: default FINAL_TEST = False missing"
        c0 = nb.cells[0].source
        assert "**References.**" in c0 or "Sources include" in c0, f"{path.name}: C0 missing References/Sources"
        assert "和" not in c0 and "，" not in c0, f"{path.name}: C0 contains stray Chinese punctuation"
        if path.name.startswith(("01_", "02_", "03_", "04_")):
            assert '"trainable_parameters"' in full_src, f"{path.name}: missing trainable_parameters logging"
        if path.name.startswith(("11_", "12_")):
            assert 'RUN_MODE = "verify"' in full_src, f"{path.name}: default RUN_MODE != verify"
            assert '"RNML v2": (V2_CORE, 10_000)' in full_src, f"{path.name}: RNML v2 bootstrap != 10_000"
            assert "for _ in range(10_000):" in full_src, f"{path.name}: factorial bootstrap != 10_000"
            assert "joint_holm_p" in full_src, f"{path.name}: joint_holm_p missing"
    print("PASS: All 12 notebooks pass nbformat, AST syntax, defaults, C0 references, and 10,000-bootstrap checks.")


def _make_fake_split(prefix, start_idx, texts, labels):
    rows = []
    for i, (t, y) in enumerate(zip(texts, labels)):
        norm = " ".join(t.strip().casefold().split())
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        rows.append({"source_id": f"{prefix}_{start_idx + i}", "text": t, "label": y, "text_sha256": h})
    return pd.DataFrame(rows)


def test_cebc_unlock_cpu():
    for nb_name, ds_name, n_cls in (("09_CEBC_banking77.ipynb", "banking77", 4), ("10_CEBC_clinc150.ipynb", "clinc150", 4)):
        nb = nbformat.read(str(NB_DIR / nb_name), as_version=4)
        # Verify C7 does not raise ValueError when FINAL_TEST=True while preserving Pool-only guards
        pool = _make_fake_split("p", 0, [f"pool utterance {i}" for i in range(8)], [0, 0, 1, 1, 2, 2, 3, 3])
        train_y = pool["label"].to_numpy()
        id_to_intent = {i: f"intent_{i}" for i in range(n_cls)}
        ns = {
            "SEED": 42,
            "FINAL_TEST": True,
            "np": np,
            "torch": torch,
            "pool": pool,
            "train_y": train_y,
            "id_to_intent": id_to_intent,
            "Counter": __import__("collections").Counter,
        }
        exec(compile(nb.cells[7].source, f"{nb_name}:C7", "exec"), ns)
        # Verify Pool-only isolation STILL rejects Val/Test IDs
        try:
            ns["assert_pool_roles"](["p_0"], ["val_0"], allow_self_pairs=False)
            raise AssertionError("assert_pool_roles failed to reject non-Pool ID")
        except ValueError:
            pass
        try:
            ns["assert_fixed_support"](["val_0", "p_2", "p_4", "p_6"], [0, 1, 2, 3])
            raise AssertionError("assert_fixed_support failed to reject non-Pool ID")
        except ValueError:
            pass

        # Verify C22/C24 contain FINAL_TEST evaluation & publish_test
        assert "CEBC Official Test" in nb.cells[22].source
        assert "def publish_test(" in nb.cells[24].source

        # Verify C18 validation_metrics works on synthetic test_result
        val_df = _make_fake_split("v", 0, [f"val utterance {i}" for i in range(4)], [0, 1, 2, 3])
        test_df = _make_fake_split("t", 0, [f"test utterance {i}" for i in range(4)], [0, 1, 2, 3])
        ns_eval = {
            "id_to_intent": id_to_intent,
            "np": np,
            "torch": torch,
            "pd": pd,
            "accuracy_score": __import__("sklearn.metrics").metrics.accuracy_score,
            "f1_score": __import__("sklearn.metrics").metrics.f1_score,
            "RUN_CEBC_API_SMOKE": False,
        }
        # Extract only validation_metrics definition from C18
        tree18 = ast.parse(nb.cells[18].source)
        vm_node = [n for n in tree18.body if isinstance(n, ast.FunctionDef) and n.name == "validation_metrics"][0]
        exec(compile(ast.Module(body=[vm_node], type_ignores=[]), f"{nb_name}:C18_vm", "exec"), ns_eval)
        fake_res = {
            "predictions": np.array([0, 1, 2, 3]),
            "support_indices": np.array([0, 2, 4, 6]),
            "max_logits": np.array([1.2, 0.9, 1.1, 0.8]),
            "pair_count": 32,
            "prediction_seconds": 0.05,
            "prediction_peak_mib": 12.0,
        }
        m = ns_eval["validation_metrics"](fake_res, test_df["label"].to_numpy(), 100)
        assert m["validation_accuracy"] == 1.0 and m["validation_macro_f1"] == 1.0
    print("PASS: 09_CEBC & 10_CEBC FINAL_TEST=True unlock & Pool-only isolation unit tests passed.")


def test_rnml_unlock_cpu():
    class DummyModel(torch.nn.Module):
        def __init__(self, n_cls=4):
            super().__init__()
            self.proj = torch.nn.Linear(4, n_cls)

        def forward(self, input_ids, attention_mask=None):
            x = input_ids.float()
            return SimpleNamespace(logits=self.proj(x))

    for nb_name in ("11_RNML_banking77.ipynb", "12_RNML_clinc150.ipynb"):
        nb = nbformat.read(str(NB_DIR / nb_name), as_version=4)
        # Check C2 allows FINAL_TEST=True when SHOT_BUDGET=None
        c2_src = nb.cells[2].source.replace("FINAL_TEST = False", "FINAL_TEST = True")
        assert 'if SHOT_BUDGET is not None:' in c2_src
        # Check C8 run_oof_fold has no FINAL_TEST block
        assert "FINAL_TEST" not in nb.cells[8].source, f"{nb_name} C8 still blocks FINAL_TEST"

        # Test C6 evaluate_model gate: False blocks "test", True allows "test" on CPU
        tree6 = ast.parse(nb.cells[6].source)
        fn_nodes = [n for n in tree6.body if isinstance(n, ast.FunctionDef) and n.name in ("begin_measurement", "end_measurement", "evaluate_model")]
        for ft_flag, should_pass in ((False, False), (True, True)):
            ns = {
                "FINAL_TEST": ft_flag,
                "BATCH_SIZE": 2,
                "DEVICE": torch.device("cpu"),
                "EXPECTED_CLASSES": 4,
                "id_to_intent": {i: f"c{i}" for i in range(4)},
                "DataLoader": torch.utils.data.DataLoader,
                "default_data_collator": __import__("transformers").default_data_collator,
                "torch": torch,
                "np": np,
                "perf_counter": __import__("time").perf_counter,
                "time": __import__("time"),
                "accuracy_score": __import__("sklearn.metrics").metrics.accuracy_score,
                "f1_score": __import__("sklearn.metrics").metrics.f1_score,
            }
            exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), f"{nb_name}:C6", "exec"), ns)
            dummy_ds = [{"input_ids": torch.tensor([1, 2, 3, 4]), "attention_mask": torch.ones(4, dtype=torch.long), "labels": i} for i in range(4)]
            dummy_frame = _make_fake_split("t", 0, [f"t {i}" for i in range(4)], [0, 1, 2, 3])
            if not should_pass:
                try:
                    ns["evaluate_model"](DummyModel(4), dummy_ds, dummy_frame, np.array([0, 1, 2, 3]), "test")
                    raise AssertionError(f"{nb_name}: evaluate_model('test') should raise when FINAL_TEST=False")
                except ValueError:
                    pass
            else:
                res = ns["evaluate_model"](DummyModel(4), dummy_ds, dummy_frame, np.array([0, 1, 2, 3]), "test")
                assert len(res["prediction_ids"]) == 4
                assert res["prediction_source_ids"] == dummy_frame["source_id"].tolist()
    print("PASS: 11_RNML & 12_RNML FINAL_TEST=True CPU/synthetic unit tests passed.")


if __name__ == "__main__":
    test_all_12_syntax_and_defaults()
    test_cebc_unlock_cpu()
    test_rnml_unlock_cpu()
    print("ALL STEP 2 UNIT TESTS PASSED.")
