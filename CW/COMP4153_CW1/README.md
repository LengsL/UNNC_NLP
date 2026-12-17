# COMP4153 Natural Language Processing — Coursework 1

**Title:** *Rank-Aware Neighbour Margin Learning for Fine-Grained Intent Classification: A Controlled Regime-Boundary and Mechanism Diagnostic*
**Author:** Senhao CHEN (20906205)

This repository contains the 12 executed Jupyter notebooks (Appendices A–L), supplementary diagnostic scripts, statistical recomputation outputs, and IEEE LaTeX paper source (`main.tex` / `main.pdf`).

---

## 1. Repository Layout

```text
CW/
├── COMP4153_CW1/
│   ├── README.md                              # Full environment, protocol, and reproduction guide
│   ├── submission.txt                         # Concise Moodle repository link & local quick-start
│   ├── requirements.txt                       # Unified Conda dependency specification (NLP_CW1)
│   ├── notebooks/                             # 12 self-contained executed Official Test notebooks (A–L)
│   │   ├── 01_SetFit_banking77.ipynb          # Appendix A — SetFit on BANKING77
│   │   ├── 02_SetFit_clinc150.ipynb           # Appendix B — SetFit on CLINC150
│   │   ├── 03_FastFit_banking77.ipynb         # Appendix C — FastFit on BANKING77
│   │   ├── 04_FastFit_clinc150.ipynb          # Appendix D — FastFit on CLINC150
│   │   ├── 05_LoRA_banking77.ipynb            # Appendix E — LoRA on BANKING77
│   │   ├── 06_LoRA_clinc150.ipynb             # Appendix F — LoRA on CLINC150
│   │   ├── 07_PiSSA_banking77.ipynb           # Appendix G — PiSSA on BANKING77
│   │   ├── 08_PiSSA_clinc150.ipynb            # Appendix H — PiSSA on CLINC150
│   │   ├── 09_CEBC_banking77.ipynb            # Appendix I — Episodic CEBC on BANKING77
│   │   ├── 10_CEBC_clinc150.ipynb             # Appendix J — Episodic CEBC on CLINC150
│   │   ├── 11_RNML_banking77.ipynb            # Appendix K — RNML 9-Condition Ablation (BANKING77, 47.38 MB)
│   │   └── 12_RNML_clinc150.ipynb             # Appendix L — RNML 9-Condition Ablation (CLINC150, 88.80 MB)
│   └── Analysis/
│       ├── phase1_experiments/                # 5/10-shot Val sweeps, mechanism sweep, 130-item manual audit
│       └── phase2_experiments/                # Full-FT/PiSSA FP16, BERT-base controls, stats CSVs, figure & audit scripts
└── RNML_IEEE_Outline/
    ├── RNML_IEEE_Outline.zip                  # LaTeX paper source archive (main.tex, .bib, figures/, variant_map.csv)
    └── RNML_IEEE_Outline/
        ├── main.tex                           # IEEEtran conference A4 source (<=8p body + Refs + 12p Appendices A–L)
        ├── references.bib                     # Verified BibTeX bibliography
        ├── main.pdf                           # Compiled 21-page PDF (8p body incl. AI Decl + Refs + 12p Appendices)
        └── figures/                           # Vector PDFs (fig01–fig03, app01–app12)
```

> **Deliverable Distinction (Coursework Issue Sheet):** `CW/RNML_IEEE_Outline/RNML_IEEE_Outline.zip` (`0.93 MB`) packages the **LaTeX paper sources** for building `main.pdf`. The **12-Notebook Moodle Source Code Archive** (`SenhaoChen_20906205_source.zip`, `~37.80 MB`) contains strictly the 12 executed `.ipynb` files (omitting `.py`, `README`, `requirements.txt`, datasets, and checkpoints) and is distributed via the pinned GitHub Release (`comp4153-cw1-submission-v1`) rather than committed to Git.

---

## 2. Environment Configurations: Historical vs. Unified vs. Isolated

All 14 notebooks (`notebooks/01–12` and `Analysis/*.ipynb`) carry the unified Jupyter kernel metadata **`NLP_CW1`**.

- **Historical Recorded Execution Environments (Original Outputs Embedded in Repo):**
  - Notebooks `01–02` (SetFit): originally executed under `setfit==1.2.0`, `sentence-transformers==6.2.0`, `transformers==5.22.1`, `datasets==5.1.0`.
  - Notebooks `03–04` (FastFit): originally executed under `fast-fit==1.2.1`, `transformers==4.44.2`, `datasets==2.21.0`, `accelerate==0.34.2`.
  - Notebooks `05–12` & Phase 2 scripts: executed under Python `3.11.18`, Windows 11, CUDA `12.6` (NVIDIA GeForce RTX 4070 12 GB), `torch==2.14.1+cu126`, `transformers==4.44.2`, `peft==0.13.2`, `datasets==2.21.0`.
- **Recommended Unified Conda Environment (`CW/COMP4153_CW1/requirements.txt`):**
  - Pinning `sentence-transformers>=3.0.0,<4.0.0` alongside `transformers==4.44.2`, `peft==0.13.2`, `datasets==2.21.0`, `accelerate==0.34.2`, `setfit==1.2.0`, `fast-fit==1.2.1`, `scikit-learn==1.7.2`, `scipy==1.15.3`, `pandas>=2.2.0`, `numpy>=1.26.0`, `matplotlib>=3.9.0`, `nbformat>=5.10.0`.
  - **Verification Boundary (`UNVERIFIED`):** Full end-to-end retraining inside a freshly created clean `NLP_CW1` environment (e.g. via `sentence-transformers<4.0.0`) has **not** been re-executed from scratch; statistical verification scripts were executed in the workspace environment `.venv/cw1_main`.
- **Optional Isolated Environments & `run_t1_1_fewshot.py` Portability:**
  - Users wishing to reproduce the original split environments may create separate `cw1_setfit` / `cw1_fastfit` virtual environments and pass `SETFIT_PYTHON` / `FASTFIT_PYTHON` when running `Analysis/phase1_experiments/run_t1_1_fewshot.py`.
  - `run_t1_1_fewshot.py` resolves worker Python interpreters in priority order: (1) `SETFIT_PYTHON` / `FASTFIT_PYTHON` env var (raising `FileNotFoundError` immediately if set to a non-existent path), (2) legacy `.venv/cw1_{setfit,fastfit}/{Scripts/python.exe,bin/python,bin/python3}`, (3) current `sys.executable`.

### Conda Setup Commands
```bash
conda create -n NLP_CW1 python=3.11 -y
conda activate NLP_CW1
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r CW/COMP4153_CW1/requirements.txt
python -m ipykernel install --user --name NLP_CW1 --display-name "NLP_CW1"
```

---

## 3. Frozen Exact-Duplicate-Filtered Protocol & Nomenclature Mapping

| Property | BANKING77 (`PolyAI/banking77`) | CLINC150 (`data_full.json`, in-scope) |
|---|---:|---:|
| In-Scope Intents ($C$) | 77 | 150 |
| Original In-Scope Train | 10,003 | 15,000 |
| Removed Cross-Split Overlaps | 7 (vs. Official Test) | 5 (3 vs. Val, 2 vs. Official Test) |
| Train Pool ($\mathcal{D}_{\text{pool}}$) | 8,996 | 14,995 |
| Validation ($\mathcal{D}_{\text{val}}$) | 1,000 | 3,000 |
| Official Held-Out Test ($\mathcal{D}_{\text{test}}$) | 3,080 | 4,500 |
| Held-Out OOS Test (Sec. V-D) | — | 1,000 |

- Exact surface-form cross-split duplicates are removed via whitespace-collapsed Unicode casefold normalisation and SHA-256 hashing (near-duplicate paraphrases are not claimed exhaustively removed).
- CLINC150 `data_full.json` SHA-256: `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`.
- Official Test is strictly isolated from Validation tuning, hyperparameter choices, and 3-fold Pool OOF Task Graph construction.

### Unified Mechanism Nomenclature (`variant_map.csv`)
Historical code IDs inside notebook JSON payloads remain unchanged for `0.000e+00` metric traceability and map to paper display names via `Analysis/phase2_experiments/variant_map.csv`:
- `standard_lora` → **LoRA** | `standard_margin_control` → **Std. Margin**
- `rnml_v1` → **RNML-L** (Lexical TF-IDF graph + ranked margin)
- `rnml_v2` → **RNML** (Pool OOF task graph + masked ranked margin + EMA prototypes)
- `task_margin_only` → **RNML-T** (Task graph + masked ranked margin, no prototypes)
- `tfidf_prototype` → **RNML-L+P** | `component_ablation` → **Fixed-1.0** | `component_ablation_matched` → **Fixed-0.7** | `random_control` → **Random**

---

## 4. Verified Official Held-Out Test Summary & Statistical Artifacts

All metrics match embedded notebook payloads at `0.000e+00` discrepancy (`verify_phase2_truth.py`). Per-seed exact McNemar tests and fixed-seed item-cluster 10,000-draw paired bootstrap CIs are stored in `Analysis/phase2_experiments/{per_seed_mcnemar,paired_cluster_bootstrap,holm_corrected_tests,seed_direction_consistency,descriptive_flip_counts}.csv`.

- **Seed-42 Baselines (`01`–`10`, FP32):** CEBC `85.65%` / `90.87%`, SetFit `87.79%` / `93.47%`, FastFit `89.12%` / `94.09%`, PiSSA `89.64%` / `94.71%`, LoRA `90.13%` / `95.16%` (B77 / C150).
- **3-Seed Controlled Ablation (`11`–`12`, FP32, seeds 42/123/456):** LoRA `89.92±0.21%` / `95.01±0.12%`, Std. Margin `90.25±0.18%` / `95.11±0.19%`, RNML-T `90.21±0.26%` / `95.04±0.22%`, RNML-L `90.15±0.14%` / `95.08±0.23%`, RNML `90.17±0.25%` / `95.04±0.23%`.
- **Supplementary FP16 References:** PiSSA (FP16) `89.64±0.31%` / `94.84±0.19%`, Full-FT (3-ep FP16) `91.50±0.15%` / `96.10±0.12%`.

---

## 5. Fresh-Clone Data Preparation, Notebook Execution & Offline Verification

Because `CW/COMP4153_CW1/data/` and `.cache/` are gitignored, prepare local data assets after cloning before running offline verification or training:

1. **Data Preparation After Fresh Clone (Two Scopes):**
   - **Scope A — Lightweight CPU Verification (`verify_phase2_truth.py`, `recompute_rigorous_stats.py`):** Requires only the two benchmark datasets (`CW/COMP4153_CW1/data/clinc150/data_full.json` verified against `CLINC_SHA256`, plus `PolyAI/banking77` in `.cache/huggingface`). Download them without downloading model weights by fetching `data_full.json` from `https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json` and caching `PolyAI/banking77` via `datasets.load_dataset("PolyAI/banking77")` with `HF_HOME=<repo>/.cache/huggingface`, then run with offline flags (`HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`, set automatically by the scripts). Note: `generate_paper_figures.py` reads notebook outputs and JSONs directly and requires no dataset cache.
   - **Scope B — Full Model & Dataset Asset Caching (for GPU Reproduction):** Run `python CW/COMP4153_CW1/Analysis/phase1_experiments/cache_assets.py` to cache both datasets plus all four HuggingFace checkpoints (`sentence-transformers/all-MiniLM-L6-v2`, `roberta-base`, `bert-base-uncased`, `microsoft/deberta-v3-base`).
2. **Accessing Large Notebooks (`11` & `12`):**
   - `11_RNML_banking77.ipynb` (`47.38 MB`) and `12_RNML_clinc150.ipynb` (`88.80 MB`) retain full 3-seed prediction payloads for exact statistical traceability and exceed GitHub's ~10 MB web notebook preview cap. Inspect them locally after `git clone`, via GitHub's **View raw** download link, or by downloading [`SenhaoChen_20906205_source.zip`](https://github.com/LengsL/UNNC_NLP/releases/tag/comp4153-cw1-submission-v1).
3. **Notebook Execution Modes:**
   - Each notebook `01`–`12` runs independently top-to-bottom:
     - **Notebooks `01–02` (SetFit):** `INSTALL_MISSING_DEPENDENCIES = False` by default (set `True` to auto-install missing packages).
     - **Notebooks `03–12`:** `INSTALL_MISSING = False` by default (set `True` to auto-install missing packages).
   - For `11_RNML_banking77.ipynb` and `12_RNML_clinc150.ipynb`:
     - `RUN_MODE = "verify"` (CPU-only): verifies embedded records, protocol invariants, and statistical tests.
     - `RUN_MODE = "reproduce"` with `FINAL_TEST = True` (CUDA GPU >= 8 GB VRAM): retrains all 3 Pool OOF folds + 27 Validation + 27 Official Test runs.
4. **RTX 4070 Serial Runtime Reference:** SetFit ~13–20 min; FastFit ~9–10 min (peaks ~6.46 GiB on B77); LoRA/PiSSA ~3–5 min (~1.76 GiB); CEBC ~25–35 min (~2.35 GiB); RNML 9-condition matrix ~90–130 min.
5. **Offline Verification, Figure Regeneration & LaTeX Audit (CPU-only):**
   ```bash
   python CW/COMP4153_CW1/Analysis/phase2_experiments/verify_phase2_truth.py
   python CW/COMP4153_CW1/Analysis/phase2_experiments/recompute_rigorous_stats.py
   python CW/COMP4153_CW1/Analysis/phase2_experiments/generate_paper_figures.py
   # final_audit_phase5.py inspects LaTeX build outputs (main.log, main.aux, main.bbl, gitignored);
   # compile CW/RNML_IEEE_Outline/RNML_IEEE_Outline/main.tex (pdflatex -> bibtex -> pdflatex -> pdflatex) first:
   python CW/COMP4153_CW1/Analysis/phase2_experiments/final_audit_phase5.py
   ```
