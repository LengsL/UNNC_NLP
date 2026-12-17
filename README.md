# COMP4153 Natural Language Processing — Coursework 1

**Title:** *Rank-Aware Neighbour Margin Learning for Fine-Grained Intent Classification: A Controlled Regime-Boundary and Mechanism Diagnostic*<br>
**Author:** Senhao CHEN (`20906205`), School of Computer Science, University of Nottingham Ningbo China<br>
**Module:** COMP4153 Natural Language Processing (Autumn 2026–2027)<br>
**Pinned Submission Version:** Git Tag [`comp4153-cw1-submission-v1`](https://github.com/LengsL/UNNC_NLP/releases/tag/comp4153-cw1-submission-v1) on branch [`main`](https://github.com/LengsL/UNNC_NLP/tree/main)

---

## Primary Deliverables

- **Final Research Paper (21-page IEEEtran Conference A4 PDF):** [main.pdf](CW/RNML_IEEE_Outline/RNML_IEEE_Outline/main.pdf) — 8-page main body (including Limitations & Amber AI Usage Declaration) + References (Pages 8–9) + 12 mandatory single-page experimental Appendices A–L (Pages 10–21).
- **12-Notebook Coursework Source Code Archive (`SenhaoChen_20906205_source.zip`, ~37.80 MB):** Downloadable via the pinned GitHub Release: [`SenhaoChen_20906205_source.zip`](https://github.com/LengsL/UNNC_NLP/releases/download/comp4153-cw1-submission-v1/SenhaoChen_20906205_source.zip) (see [Release Page](https://github.com/LengsL/UNNC_NLP/releases/tag/comp4153-cw1-submission-v1)). Contains **strictly** the 12 executed Official Test notebooks (`SenhaoChen_20906205_<Method>_<Dataset>.ipynb`) with all quantitative outputs and embedded prediction payloads retained, following the COMP4153 Coursework 1 Issue Sheet.
- **LaTeX Paper Source Archive (`RNML_IEEE_Outline.zip`, 0.93 MB):** [CW/RNML_IEEE_Outline/RNML_IEEE_Outline.zip](CW/RNML_IEEE_Outline/RNML_IEEE_Outline.zip) — self-contained LaTeX compilation sources (`main.tex`, `references.bib`, `variant_map.csv`, `figures/*.pdf`); distinct from the 12-notebook Moodle Source Code ZIP above.
- **Full Environment, Protocol & Reproduction Guide:** [CW/COMP4153_CW1/README.md](CW/COMP4153_CW1/README.md) and [CW/COMP4153_CW1/submission.txt](CW/COMP4153_CW1/submission.txt).

---

## Official Executed Notebooks (Mapped 1-to-1 to Appendices A–L)

| App. | Method | Dataset | Notebook Link | File Size |
| :---: | :--- | :--- | :--- | ---: |
| **A** | SetFit | BANKING77 | [01_SetFit_banking77.ipynb](CW/COMP4153_CW1/notebooks/01_SetFit_banking77.ipynb) | 1.68 MB |
| **B** | SetFit | CLINC150 | [02_SetFit_clinc150.ipynb](CW/COMP4153_CW1/notebooks/02_SetFit_clinc150.ipynb) | 2.76 MB |
| **C** | FastFit | BANKING77 | [03_FastFit_banking77.ipynb](CW/COMP4153_CW1/notebooks/03_FastFit_banking77.ipynb) | 1.84 MB |
| **D** | FastFit | CLINC150 | [04_FastFit_clinc150.ipynb](CW/COMP4153_CW1/notebooks/04_FastFit_clinc150.ipynb) | 2.85 MB |
| **E** | LoRA | BANKING77 | [05_LoRA_banking77.ipynb](CW/COMP4153_CW1/notebooks/05_LoRA_banking77.ipynb) | 1.76 MB |
| **F** | LoRA | CLINC150 | [06_LoRA_clinc150.ipynb](CW/COMP4153_CW1/notebooks/06_LoRA_clinc150.ipynb) | 2.81 MB |
| **G** | PiSSA | BANKING77 | [07_PiSSA_banking77.ipynb](CW/COMP4153_CW1/notebooks/07_PiSSA_banking77.ipynb) | 1.76 MB |
| **H** | PiSSA | CLINC150 | [08_PiSSA_clinc150.ipynb](CW/COMP4153_CW1/notebooks/08_PiSSA_clinc150.ipynb) | 2.81 MB |
| **I** | CEBC | BANKING77 | [09_CEBC_banking77.ipynb](CW/COMP4153_CW1/notebooks/09_CEBC_banking77.ipynb) | 1.72 MB |
| **J** | CEBC | CLINC150 | [10_CEBC_clinc150.ipynb](CW/COMP4153_CW1/notebooks/10_CEBC_clinc150.ipynb) | 2.80 MB |
| **K** | RNML (9-condition) | BANKING77 | [11_RNML_banking77.ipynb](CW/COMP4153_CW1/notebooks/11_RNML_banking77.ipynb) | 47.38 MB\* |
| **L** | RNML (9-condition) | CLINC150 | [12_RNML_clinc150.ipynb](CW/COMP4153_CW1/notebooks/12_RNML_clinc150.ipynb) | 88.80 MB\* |

> \* **GitHub Web Preview Notice:** Notebooks `11_RNML_banking77.ipynb` (`47.38 MB`) and `12_RNML_clinc150.ipynb` (`88.80 MB`) retain full 3-seed Official Test and Validation per-example prediction payloads to guarantee exact statistical reproducibility and therefore exceed GitHub's ~10 MB web notebook renderer limit. To inspect or run them locally, either download [`SenhaoChen_20906205_source.zip`](https://github.com/LengsL/UNNC_NLP/releases/download/comp4153-cw1-submission-v1/SenhaoChen_20906205_source.zip) from the Release, click **View raw** on the GitHub file page, or clone the repository and open in JupyterLab / VS Code (`git clone https://github.com/LengsL/UNNC_NLP.git`).

---

## Statistical Evidence & Supplementary Diagnostics

- **Claim Traceability & Statistical Audits:**
  - [Evidence Manifest (CSV)](CW/RNML_IEEE_Outline/EVIDENCE_MANIFEST.csv) | [Statistical Audit Report](CW/RNML_IEEE_Outline/STATISTICAL_AUDIT.md)
  - [Variant Nomenclature Map (`variant_map.csv`)](CW/COMP4153_CW1/Analysis/phase2_experiments/variant_map.csv)
  - [Holm-Corrected McNemar Tests (`holm_corrected_tests.csv`, 182 tests)](CW/COMP4153_CW1/Analysis/phase2_experiments/holm_corrected_tests.csv)
  - [Item-Cluster Paired Bootstrap CIs (`paired_cluster_bootstrap.csv`, 66 contrasts)](CW/COMP4153_CW1/Analysis/phase2_experiments/paired_cluster_bootstrap.csv)
  - [Per-Seed Exact McNemar (`per_seed_mcnemar.csv`)](CW/COMP4153_CW1/Analysis/phase2_experiments/per_seed_mcnemar.csv) | [Seed Direction Consistency (`seed_direction_consistency.csv`)](CW/COMP4153_CW1/Analysis/phase2_experiments/seed_direction_consistency.csv)
- **Supplementary Experiments & Error Audit:**
  - [Phase 1 Experiments (`CW/COMP4153_CW1/Analysis/phase1_experiments/`)](CW/COMP4153_CW1/Analysis/phase1_experiments): Exploratory 5/10-shot Validation sweep, 15-config mechanism sweep, and 130-item manual four-category error audit (`manual_error_audit.csv`, `t1_1_results.json`, `t1_2_results.json`).
  - [Phase 2 Controls & Verification (`CW/COMP4153_CW1/Analysis/phase2_experiments/`)](CW/COMP4153_CW1/Analysis/phase2_experiments): Full-FT & PiSSA FP16 controls, Seed-42 calibration/OOS/CLS geometry diagnostics, second-backbone `bert-base-uncased` (3-ep & 6-ep) controls, offline verification scripts, and figure generator.
  - Diagnostic notebooks: [RNML_Post_Experiment_Audit.ipynb](CW/COMP4153_CW1/Analysis/RNML_Post_Experiment_Audit.ipynb) & [RNML_Representation_Diagnostic.ipynb](CW/COMP4153_CW1/Analysis/RNML_Representation_Diagnostic.ipynb) (`20.46 MiB`).

---

## Three Reviewer Workflows

1. **Quick Review (~5 min, Browser / PDF only):** Open [main.pdf](CW/RNML_IEEE_Outline/RNML_IEEE_Outline/main.pdf) alongside [EVIDENCE_MANIFEST.csv](CW/RNML_IEEE_Outline/EVIDENCE_MANIFEST.csv) and [STATISTICAL_AUDIT.md](CW/RNML_IEEE_Outline/STATISTICAL_AUDIT.md).
2. **Evidence Verification (CPU-only, ~1–2 min after clone & data cache):** Clone the repository, follow the **Lightweight CPU Verification** data step in [CW/COMP4153_CW1/README.md](CW/COMP4153_CW1/README.md), and run `verify_phase2_truth.py`, `recompute_rigorous_stats.py`, and `generate_paper_figures.py` (`0.000e+00` metric discrepancy against embedded notebook outputs). Compile `main.tex` locally before running `final_audit_phase5.py`.
3. **Full Reproduction (CUDA GPU >= 8 GB VRAM):** Create the Conda `NLP_CW1` environment using [requirements.txt](CW/COMP4153_CW1/requirements.txt), run `cache_assets.py`, and execute Notebooks `01–12` top-to-bottom (`INSTALL_MISSING = True` / `INSTALL_MISSING_DEPENDENCIES = True` if needed; `RUN_MODE = "reproduce"` in `11`–`12`). See [CW/COMP4153_CW1/README.md](CW/COMP4153_CW1/README.md) for environment caveats (an end-to-end clean fresh-environment GPU rerun has not been re-executed and is documented as `UNVERIFIED`).
