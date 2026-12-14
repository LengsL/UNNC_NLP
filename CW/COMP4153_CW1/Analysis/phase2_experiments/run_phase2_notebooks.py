"""Resumable strictly-serial Phase 2 notebook executor for Official Test."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "CW" / "COMP4153_CW1" / "notebooks"
OUT_DIR = Path(__file__).resolve().parent
LOG_PATH = OUT_DIR / "t0_1_execution_log.json"

VENV_PYTHON = {
    "cw1_setfit": ROOT / ".venv" / "cw1_setfit" / "Scripts" / "python.exe",
    "cw1_fastfit": ROOT / ".venv" / "cw1_fastfit" / "Scripts" / "python.exe",
    "NLP_CW1": ROOT / ".venv" / "cw1_main" / "Scripts" / "python.exe",
}

BATCHES = {
    "a1": [
        "05_LoRA_banking77.ipynb",
        "06_LoRA_clinc150.ipynb",
        "07_PiSSA_banking77.ipynb",
        "08_PiSSA_clinc150.ipynb",
        "01_SetFit_banking77.ipynb",
        "02_SetFit_clinc150.ipynb",
    ],
    "a2": [
        "03_FastFit_banking77.ipynb",
        "04_FastFit_clinc150.ipynb",
    ],
    "a3": [
        "11_RNML_banking77.ipynb",
        "12_RNML_clinc150.ipynb",
    ],
    "c": [
        "09_CEBC_banking77.ipynb",
        "10_CEBC_clinc150.ipynb",
    ],
}


def expected_kernel(nb_name: str) -> str:
    if nb_name.startswith(("01_", "02_")):
        return "cw1_setfit"
    if nb_name.startswith(("03_", "04_")):
        return "cw1_fastfit"
    return "NLP_CW1"


def inspect_notebook_records(nb: nbformat.NotebookNode) -> dict:
    errors = []
    val_records = []
    test_records = []
    oof_count = 0
    for idx, cell in enumerate(nb.cells):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append((idx, out.get("ename"), out.get("evalue")))
            data = out.get("data", {})
            if isinstance(data, dict) and "application/json" in data:
                payload = data["application/json"]
                if not isinstance(payload, dict):
                    continue
                if payload.get("schema") == "rnml.pool_lora_oof.v1":
                    oof_count += 1
                    continue
                meta = payload.get("metadata", {})
                split = str(meta.get("split", "")).lower()
                if split == "validation":
                    val_records.append(meta)
                elif split == "test":
                    test_records.append(meta)
    return {
        "errors": errors,
        "oof_count": oof_count,
        "validation_count": len(val_records),
        "test_count": len(test_records),
        "validation_summary": val_records,
        "test_summary": test_records,
    }


def is_already_complete(nb_name: str, nb: nbformat.NotebookNode) -> bool:
    info = inspect_notebook_records(nb)
    if info["errors"]:
        return False
    raw = json.dumps(nb)
    if "ChatGPT" in raw:
        return False
    if nb_name.startswith(("11_", "12_")):
        return info["oof_count"] >= 3 and info["validation_count"] >= 27 and info["test_count"] >= 27
    return info["validation_count"] >= 1 and info["test_count"] >= 1


def run_one_child(nb_name: str) -> None:
    import asyncio
    if sys.platform.startswith("win") and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    nb_path = NB_DIR / nb_name
    kernel_name = expected_kernel(nb_name)
    nb = nbformat.read(nb_path, as_version=4)
    print(f"[CHILD START] {nb_name} using kernel={kernel_name}", flush=True)
    t0 = time.perf_counter()
    client = NotebookClient(
        nb,
        timeout=None,
        kernel_name=kernel_name,
        resources={"metadata": {"path": str(NB_DIR)}},
    )
    client.execute()
    elapsed = time.perf_counter() - t0
    info = inspect_notebook_records(nb)
    if info["errors"]:
        raise RuntimeError(f"{nb_name} produced cell errors: {info['errors']}")
    if nb_name.startswith(("11_", "12_")):
        if info["test_count"] != 27 or info["validation_count"] < 27:
            raise RuntimeError(f"{nb_name} missing reproduced records: {info}")
    else:
        if info["validation_count"] < 1 or info["test_count"] < 1:
            raise RuntimeError(f"{nb_name} missing Val/Test records: {info}")
    raw_text = nbformat.writes(nb)
    if "ChatGPT" in raw_text:
        raise RuntimeError(f"{nb_name} still contains forbidden 'ChatGPT' string after execution!")
    tmp = nb_path.with_suffix(".tmp")
    tmp.write_text(raw_text, encoding="utf-8")
    tmp.replace(nb_path)
    print(f"[CHILD DONE] {nb_name} in {elapsed/60:.2f} min | Val={info['validation_count']} Test={info['test_count']}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid Windows pyzmq/tornado interpreter-teardown invalid-handle crash (0xC0000008) after clean save
    os._exit(0)


def run_parent(nb_list: list[str], force: bool = False) -> None:
    log_data = json.loads(LOG_PATH.read_text(encoding="utf-8")) if LOG_PATH.exists() else {}
    env = os.environ.copy()
    env["HF_HOME"] = str(ROOT / ".cache" / "huggingface")
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_XET"] = "1"
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUTF8"] = "1"
    for var, sub in (
        ("IPYTHONDIR", "ipython"),
        ("JUPYTER_RUNTIME_DIR", "jupyter_runtime"),
        ("JUPYTER_DATA_DIR", "jupyter_data"),
        ("JUPYTER_CONFIG_DIR", "jupyter_config"),
    ):
        d = ROOT / ".cache" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[var] = str(d)

    for nb_name in nb_list:
        nb_path = NB_DIR / nb_name
        nb_existing = nbformat.read(nb_path, as_version=4)
        if not force and is_already_complete(nb_name, nb_existing):
            print(f"[SKIP] {nb_name} already has clean Validation + Official Test outputs.", flush=True)
            info = inspect_notebook_records(nb_existing)
            log_data[nb_name] = {
                "status": "complete",
                "validation_count": info["validation_count"],
                "test_count": info["test_count"],
                "oof_count": info["oof_count"],
            }
            LOG_PATH.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
            continue

        kname = expected_kernel(nb_name)
        py_exe = VENV_PYTHON[kname]
        cmd = [str(py_exe), "-u", str(Path(__file__).resolve()), "--child", nb_name]
        print(f"=== Launching {nb_name} (kernel={kname}) ===", flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, env=env, cwd=str(ROOT), check=True)
        elapsed = time.perf_counter() - t0
        nb_done = nbformat.read(nb_path, as_version=4)
        info = inspect_notebook_records(nb_done)
        log_data[nb_name] = {
            "status": "complete",
            "elapsed_seconds": round(elapsed, 2),
            "validation_count": info["validation_count"],
            "test_count": info["test_count"],
            "oof_count": info["oof_count"],
            "test_metrics": [
                {
                    "method": m.get("method"),
                    "seed": m.get("seed"),
                    "variant": (m.get("configuration") or {}).get("variant"),
                    "accuracy": m.get("accuracy"),
                    "macro_f1": m.get("macro_f1"),
                }
                for m in info["test_summary"]
            ],
        }
        tmp = LOG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
        tmp.replace(LOG_PATH)
        print(f"=== Verified & Logged {nb_name} ({elapsed/60:.2f} min) ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=list(BATCHES.keys()), default=None)
    parser.add_argument("--notebooks", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--child", type=str, default=None)
    args = parser.parse_args()

    if args.child:
        run_one_child(args.child)
        return
    if args.batch:
        nb_list = BATCHES[args.batch]
    elif args.notebooks:
        nb_list = args.notebooks
    else:
        raise ValueError("Provide --batch or --notebooks")
    run_parent(nb_list, force=args.force)


if __name__ == "__main__":
    main()
