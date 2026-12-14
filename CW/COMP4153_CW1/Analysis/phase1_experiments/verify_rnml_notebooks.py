"""Non-destructive end-to-end RUN_MODE='verify' check on 11_RNML and 12_RNML (CPU/offline)."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HF_HOME = ROOT / ".cache" / "huggingface"
os.environ["HF_HOME"] = str(HF_HOME)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import nbformat
import IPython.display as ipydisp


def run_verify(nb_name):
    nb_path = ROOT / "CW" / "COMP4153_CW1" / "notebooks" / nb_name
    os.environ["RNML_NOTEBOOK"] = str(nb_path)
    nb = nbformat.read(str(nb_path), as_version=4)

    # Silence display() output spam while still exercising MIME payload dicts
    orig_display = ipydisp.display
    ipydisp.display = lambda *a, **kw: None
    ns = {}
    try:
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            code = compile(cell.source, f"{nb_name}:C{idx}", "exec")
            exec(code, ns)
    finally:
        ipydisp.display = orig_display

    assert ns["RUN_MODE"] == "verify"
    assert ns["FINAL_TEST"] is False
    assert len(ns["HISTORICAL_RESULT"][1]) == 27
    assert len(ns["HISTORICAL_RESULT"][0]) == 3
    assert ns["SAVED_TEST_RECORDS"] == {}
    assert len(ns["paired_comparisons"]) == 39
    print(f"PASS {nb_name} verify mode: 27 historical Validation fits, 3 OOF folds, 39 paired comparisons (10,000 bootstrap).", flush=True)


if __name__ == "__main__":
    run_verify("11_RNML_banking77.ipynb")
    run_verify("12_RNML_clinc150.ipynb")
    print("ALL RNML VERIFY-MODE CHECKS PASSED.")
