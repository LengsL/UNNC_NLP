# COMP4153 Natural Language Processing — Coursework 1

**Title:** *Rank-Aware Neighbour Margin Learning for Fine-Grained Intent Classification: A Controlled Regime-Boundary and Mechanism Diagnostic*

This repository contains the complete, self-contained experimental notebooks, supplementary diagnostic scripts, verified single-source-of-truth result logs, and the IEEE conference paper source (`main.tex` / `main.pdf`) for COMP4153 Coursework 1 at the University of Nottingham Ningbo China (UNNC).

---

## 1. Repository Layout

```text
CW/
├── COMP4153_CW1/
│   ├── README.md                              # Project documentation and reproduction guide
│   ├── submission.txt                         # Moodle code-submission guide (remote repo link + local setup)
│   ├── requirements.txt                       # Core pinned environment specification (NLP_CW1 + SetFit/FastFit notes)
│   ├── notebooks/                             # 12 self-contained, fully executed Official Test notebooks (Appendices A–L)
│   │   ├── 01_SetFit_banking77.ipynb          # Appendix A — SetFit on BANKING77
│   │   ├── 02_SetFit_clinc150.ipynb           # Appendix B — SetFit on CLINC150
│   │   ├── 03_FastFit_banking77.ipynb         # Appendix C — FastFit on BANKING77
│   │   ├── 04_FastFit_clinc150.ipynb          # Appendix D — FastFit on CLINC150
│   │   ├── 05_LoRA_banking77.ipynb            # Appendix E — Standard LoRA on BANKING77
│   │   ├── 06_LoRA_clinc150.ipynb             # Appendix F — Standard LoRA on CLINC150
│   │   ├── 07_PiSSA_banking77.ipynb           # Appendix G — PiSSA on BANKING77
│   │   ├── 08_PiSSA_clinc150.ipynb            # Appendix H — PiSSA on CLINC150
│   │   ├── 09_CEBC_banking77.ipynb            # Appendix I — Episodic CEBC on BANKING77
│   │   ├── 10_CEBC_clinc150.ipynb             # Appendix J — Episodic CEBC on CLINC150
│   │   ├── 11_RNML_banking77.ipynb            # Appendix K — RNML v1 & v2 (9 conditions × 3 seeds) on BANKING77
│   │   └── 12_RNML_clinc150.ipynb             # Appendix L — RNML v1 & v2 (9 conditions × 3 seeds) on CLINC150
│   └── Analysis/
│       ├── phase1_experiments/                # Few-shot (5/10-shot), RNML v2 mechanism ablation, manual 4-category error audit
│       └── phase2_experiments/                # Full-FT & 3-seed PiSSA, BERT-base second backbone, calibration/OOS/geometry, figure & audit scripts
└── RNML_IEEE_Outline/RNML_IEEE_Outline/
    ├── main.tex                               # IEEEtran conference A4 paper source (7-page main body + 1p References + 12p Appendices A–L)
    ├── references.bib                         # Complete IEEE bibliography
    ├── main.pdf                               # Compiled 20-page PDF
    └── figures/                               # Publication vector PDFs (fig01–fig03, app01–app12)
```

---

## 2. Frozen Zero-Leakage Protocol (Protocol v2.0)

All 12 notebooks and supplementary scripts share the exact same inline leakage-audited protocol:

| Property | BANKING77 (`PolyAI/banking77`) | CLINC150 (`data_full.json`, in-scope) |
|---|---:|---:|
| In-Scope Intents ($C$) | 77 | 150 |
| Original In-Scope Train | 10,003 | 15,000 |
| Removed Cross-Split Overlaps | 7 (vs. Official Test) | 5 (3 vs. Val, 2 vs. Official Test) |
| Train Pool ($\mathcal{D}_{\text{pool}}$) | 8,996 | 14,995 |
| Validation ($\mathcal{D}_{\text{val}}$) | 1,000 | 3,000 |
| Official Held-Out Test ($\mathcal{D}_{\text{test}}$) | 3,080 | 4,500 |
| Held-Out OOS Test (Sec. V-D) | — | 1,000 |

- Exact duplicate checks use whitespace-collapsed Unicode casefold normalisation and SHA-256 hashing.
- Official Test splits are strictly untouched during development, hyperparameter selection, and 3-fold Pool OOF Task Graph construction; Official Test is evaluated once on frozen configurations (`FINAL_TEST = True`).
- CLINC150 `data_full.json` integrity is verified against SHA-256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`.

---

## 3. Verified Official Held-Out Test Results

All metrics below are independently verified at `0.000e+00` discrepancy against the embedded prediction payloads in `notebooks/01–12` via `Analysis/phase2_experiments/verify_phase2_truth.py`.

### Block A — Single-Seed Submitted Notebooks (Seed 42, FP32 PEFT)
| Method | Notebook(s) | Backbone | BANKING77 Test Acc / F1 | CLINC150 Test Acc / F1 |
|---|---|---|---:|---:|
| CEBC | `09`, `10` | `bert-base-uncased` | 85.65% / 85.32% | 90.87% / 90.71% |
| SetFit | `01`, `02` | `all-MiniLM-L6-v2` | 87.79% / 87.51% | 93.47% / 93.45% |
| FastFit | `03`, `04` | `roberta-base` | 89.12% / 89.07% | 94.09% / 94.08% |
| PiSSA (FP32) | `07`, `08` | `roberta-base` PEFT | 89.64% / 89.65% | 94.71% / 94.66% |
| **Standard LoRA (s42 ref)** | `05`, `06` | `roberta-base` PEFT | **90.13% / 90.12%** | **95.16% / 95.11%** |

### Block B — 3-Seed Controlled PEFT Matrix (`11`, `12`, FP32) & Supplementary FP16 References
| Method | Seeds | BANKING77 Test Acc / F1 | CLINC150 Test Acc / F1 |
|---|---|---:|---:|
| PiSSA (T0-2, FP16) | 42, 123, 456 | 89.64 ± 0.31% / 89.64 ± 0.33% | 94.84 ± 0.19% / 94.80 ± 0.20% |
| Standard LoRA (ref) | 42, 123, 456 | 89.92 ± 0.21% / 89.91 ± 0.22% | 95.01 ± 0.12% / 94.97 ± 0.12% |
| **Standard Margin (ctrl)** | 42, 123, 456 | **90.25 ± 0.18% / 90.24 ± 0.18%** | **95.11 ± 0.19% / 95.07 ± 0.19%** |
| Task Margin Only | 42, 123, 456 | 90.21 ± 0.26% / 90.20 ± 0.26% | 95.04 ± 0.22% / 95.00 ± 0.22% |
| RNML v1 (TF-IDF) | 42, 123, 456 | 90.15 ± 0.14% / 90.13 ± 0.14% | 95.08 ± 0.23% / 95.04 ± 0.23% |
| RNML v2 (Task + Proto) | 42, 123, 456 | 90.17 ± 0.25% / 90.16 ± 0.24% | 95.04 ± 0.23% / 95.00 ± 0.23% |
| **Full-FT CE (3-Ep FP16)** | 42, 123, 456 | **91.50 ± 0.15% / 91.48 ± 0.15%** | **96.10 ± 0.12% / 96.09 ± 0.13%** |

---

## 4. Environment Setup & Local Reproduction

Because upstream `setfit==1.2.0` requires `transformers>=5.x` while `peft==0.13.2` and `fast-fit==1.2.1` require `transformers==4.44.2`, the 12 notebooks use three clean Python 3.11 virtual environments (tested on NVIDIA GeForce RTX 4070 12 GB, CUDA 12.6, Python 3.11.18):

1. **Core PEFT / CEBC / RNML Environment (`NLP_CW1`, Notebooks `05`–`12` + `Analysis/`)**:
   ```bash
   python -m venv .venv/cw1_main
   # Activate .venv/cw1_main, then install CUDA PyTorch + pinned core dependencies:
   pip install -r CW/COMP4153_CW1/requirements.txt
   python -m ipykernel install --user --name NLP_CW1 --display-name "NLP_CW1"
   ```
2. **SetFit Environment (`cw1_setfit`, Notebooks `01`–`02`)**:
   ```bash
   python -m venv .venv/cw1_setfit
   # Activate .venv/cw1_setfit, install CUDA PyTorch, then:
   pip install setfit==1.2.0 sentence-transformers==6.2.0 transformers==5.22.1 datasets==5.1.0 huggingface-hub==2.4.0 scikit-learn==1.9.1 pandas numpy scipy matplotlib ipykernel
   python -m ipykernel install --user --name cw1_setfit --display-name "cw1_setfit"
   ```
3. **FastFit Environment (`cw1_fastfit`, Notebooks `03`–`04`)**:
   ```bash
   python -m venv .venv/cw1_fastfit
   # Activate .venv/cw1_fastfit, install CUDA PyTorch, then:
   pip install fast-fit==1.2.1 transformers==4.44.2 datasets==2.21.0 accelerate==0.34.2 scikit-learn pandas numpy scipy matplotlib ipykernel
   python -m ipykernel install --user --name cw1_fastfit --display-name "cw1_fastfit"
   ```

### Running Notebooks & Verification Scripts
- Each notebook `01`–`12` runs independently from top to bottom and includes an inline dependency check cell (`INSTALL_MISSING = False` by default; flip to `True` only if you want automatic package installation).
- For `11_RNML_banking77.ipynb` and `12_RNML_clinc150.ipynb`:
  - Set `RUN_MODE = "verify"` (CPU-only, fast) to verify all embedded records, protocol invariants, and statistical tests.
  - Set `RUN_MODE = "reproduce"` and `FINAL_TEST = True` (CUDA required) to refit all 3 Pool OOF folds + 27 Validation + 27 Official Test models from scratch.
- To independently verify all numbers across the 12 notebooks, figures, and compiled paper:
  ```bash
  python CW/COMP4153_CW1/Analysis/phase2_experiments/verify_phase2_truth.py
  python CW/COMP4153_CW1/Analysis/phase2_experiments/generate_paper_figures.py
  python CW/COMP4153_CW1/Analysis/phase2_experiments/final_audit_phase5.py
  ```

---

## 5. AI Usage Policy

This project complies with the module's updated **Green** AI policy. Generative AI coding and editorial assistants (**Google Antigravity / Gemini** and **OpenAI Codex**) were used for structured refactoring, offline batching scripts, layout auditing, and UK academic English proofreading, with all protocols, formulations, executed outputs, and statistical analyses independently verified on local hardware.
