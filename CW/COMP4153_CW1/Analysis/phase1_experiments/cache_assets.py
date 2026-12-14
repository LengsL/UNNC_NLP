"""Pre-cache datasets and HuggingFace models into workspace .cache/huggingface and data/."""

import hashlib
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HF_HOME = ROOT / ".cache" / "huggingface"
HF_HOME.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_HOME)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
os.environ.pop("HF_ENDPOINT", None)

from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

CLINC_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
CLINC_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
CLINC_LOCAL = ROOT / "CW" / "COMP4153_CW1" / "data" / "clinc150" / "data_full.json"

print(f"HF_HOME = {HF_HOME} | HF_ENDPOINT = {os.environ.get('HF_ENDPOINT')}", flush=True)

# 1. CLINC150 original JSON
CLINC_LOCAL.parent.mkdir(parents=True, exist_ok=True)
if not CLINC_LOCAL.exists() or hashlib.sha256(CLINC_LOCAL.read_bytes()).hexdigest() != CLINC_SHA256:
    print(f"Downloading {CLINC_URL} -> {CLINC_LOCAL}", flush=True)
    with urllib.request.urlopen(CLINC_URL, timeout=60) as resp:
        content = resp.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != CLINC_SHA256:
        raise RuntimeError(f"CLINC SHA-256 mismatch: {digest} != {CLINC_SHA256}")
    CLINC_LOCAL.write_bytes(content)
print(f"Verified CLINC150 data_full.json SHA-256: {CLINC_SHA256}", flush=True)

# 2. HuggingFace datasets
for ds_name in ("PolyAI/banking77", "DeepPavlov/clinc150"):
    print(f"Caching dataset: {ds_name}", flush=True)
    ds = load_dataset(ds_name, "default") if ds_name == "DeepPavlov/clinc150" else load_dataset(ds_name)
    print(f"  Splits: {list(ds.keys())}", flush=True)

# 3. HuggingFace models & tokenizers (safetensors or pytorch_model.bin only, skipping TF/Flax/ONNX)
model_specs = [
    ("sentence-transformers/all-MiniLM-L6-v2", ["*.json", "*.txt", "1_Pooling/*", "model.safetensors"]),
    ("roberta-base", ["*.json", "*.txt", "model.safetensors"]),
    ("bert-base-uncased", ["*.json", "*.txt", "model.safetensors"]),
    ("microsoft/deberta-v3-base", ["*.json", "*.txt", "*.model", "pytorch_model.bin"]),
]
for model_name, patterns in model_specs:
    print(f"Caching snapshot: {model_name}", flush=True)
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            snap = snapshot_download(repo_id=model_name, allow_patterns=patterns)
            print(f"  Snapshot ready in {time.perf_counter()-t0:.1f}s -> {snap}", flush=True)
            break
        except Exception as exc:
            print(f"  Attempt {attempt+1} failed: {exc}", flush=True)
            time.sleep(3)
    else:
        raise RuntimeError(f"Failed to download {model_name}")

# 4. Offline verification check
os.environ["HF_HUB_OFFLINE"] = "1"
for model_name, _ in model_specs:
    AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    AutoModel.from_pretrained(model_name, local_files_only=True)
    print(f"  Offline load OK: {model_name}", flush=True)

print("ALL ASSETS CACHED AND OFFLINE-VERIFIED SUCCESSFULLY.", flush=True)
