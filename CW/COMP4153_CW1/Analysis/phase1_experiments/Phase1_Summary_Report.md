# Phase 1 Summary Report & Stage-Gate Dossier

**Status**: COMPLETE (All Phase 1 steps verified on RTX 4070 12 GB; **Official Test untouched**)  
**Constraint Verified**: Zero trained models evaluated Official Test (`protocol["test"]`) during Phase 1. All Phase 1 metrics below are strictly **Pool -> Validation** only.

---

## 1. Step 1 — Locked Environments & Offline Assets Verification

- **Hardware**: NVIDIA GeForce RTX 4070 (12 GB VRAM), single-GPU strictly serial execution.
- **Clean Virtual Environments** (under gitignored `.venv\`; zero `ChatGPT` path references):
  - `.venv\cw1_main` (Jupyter kernel `NLP_CW1`): Python `3.11.18`, `torch==2.14.1+cu126`, `transformers==4.44.2`, `peft==0.13.2`, `datasets==2.21.0`, `accelerate==1.15.0`, `huggingface-hub==0.36.2`, `scikit-learn==1.7.2`, `scipy==1.15.3`.
  - `.venv\cw1_setfit` (Jupyter kernel `cw1_setfit`): Python `3.11.18`, `torch==2.14.1+cu126`, `setfit==1.2.0`, `sentence-transformers==6.2.0`, `transformers==5.22.1`, `datasets==5.1.0`, `huggingface-hub==2.4.0`, `scikit-learn==1.9.1`.
  - `.venv\cw1_fastfit` (Jupyter kernel `cw1_fastfit`): Python `3.11.18`, `torch==2.14.1+cu126`, `fast-fit==1.2.1`, `transformers==4.44.2`, `datasets==2.21.0`, `accelerate==0.34.2`.
- **Offline HF Cache (`D:\study\UNNC\PHD\Grade1\NLP\UNNC_NLP\.cache\huggingface`)**:
  - Models verified offline: `sentence-transformers/all-MiniLM-L6-v2`, `roberta-base`, `bert-base-uncased`, `microsoft/deberta-v3-base`.
  - Datasets verified offline: `PolyAI/banking77`, `DeepPavlov/clinc150`, and `CW/COMP4153_CW1/data/clinc150/data_full.json` (SHA-256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`).

---

## 2. Step 2 — Notebook Fixes, `FINAL_TEST=True` Unlock & Verification

Patched via `CW/COMP4153_CW1/Analysis/phase1_experiments/patch_notebooks.py` (preserving existing Validation/OOF cell payloads and keeping default `FINAL_TEST = False`, `RUN_MODE = "verify"`):
- `01/02_SetFit`: Updated kernel guidance (`cw1_setfit`), added `**References.**`, and added trainable/total parameter count logging.
- `03/04_FastFit`: Fixed kernel guidance (`cw1_fastfit`), fixed mixed-language citation (`Yehudai 和 Bandel，NAACL 2024` -> `Yehudai and Bandel, NAACL 2024`), added parameter count logging.
- `08_PiSSA_clinc150`: Added missing `**References.**` matching `07_PiSSA_banking77`.
- `09/10_CEBC`: Unlocked `FINAL_TEST=True` via read-only Official Test evaluation using the same Pool-only `support_bank` and `publish_test(...)` while preserving `assert_pool_roles` and `assert_fixed_support`.
- `11/12_RNML`: Unlocked `FINAL_TEST=True` in `evaluate_model(..., split="test")`, OOF fold runner, `SAVED_TEST_RECORDS`, `publish_test`/`verify_test_record`/`emit_test`; unified `10,000` bootstrap draws across `RNML v2` and `factorial_analysis`, added 39-test `joint_holm_p`, and added `OFFICIAL TEST SUMMARY` block.

**Verification Results**:
- `test_final_test_unlock.py`: **ALL STEP 2 UNIT TESTS PASSED** across all 12 notebooks (`nbformat` + AST syntax + `10_000` bootstrap + synthetic `FINAL_TEST=True` Pool isolation on `09–12`).
- `verify_rnml_notebooks.py`: **ALL RNML VERIFY-MODE CHECKS PASSED** for `11_RNML_banking77.ipynb` and `12_RNML_clinc150.ipynb` (27 historical Validation fits, 3 OOF folds, Task Graph SHA-256 verified, 39 paired tests @ 10,000 bootstrap, `min joint_holm_p = 1.00000`).

---

## 3. Step 3 — SetFit Locked-Environment Validation Regression

Source: `CW/COMP4153_CW1/Analysis/phase1_experiments/setfit_regression.json` (Seed `42`, RTX 4070, `.venv\cw1_setfit`).

| Dataset | Split | Acc % | Hist Acc % | ΔAcc (pp) | Macro-F1 % | Hist F1 % | ΔF1 (pp) | Trainable Params | Train s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BANKING77 | Validation | 86.50 | 86.50 | +0.00 | 85.61 | 85.62 | -0.02 | 22,742,861 | 228.3 | 711.4 |
| CLINC150 | Validation | 93.07 | 92.87 | +0.20 | 92.98 | 92.81 | +0.17 | 22,770,966 | 438.8 | 453.7 |

Both datasets fall well within the `±1.5 pp` equivalence gate (`+0.00 pp` and `+0.20 pp`).

---

## 4. Step 4A — `T1-2`: RNML v2 Mechanism Fix & Sensitivity Ablation (Validation Only)

Source: `CW/COMP4153_CW1/Analysis/phase1_experiments/t1_2_summary.md` & `t1_2_results.json`.
Fixed Pool OOF Task Graph diagnostics:
- **BANKING77**: `c1` (`329` edges, `1` empty row), `c2` (`182` edges, `10` empty rows), `f2` (`156` edges, `14` empty rows).
- **CLINC150**: `c1` (`390` edges, `16` empty rows), `c2` (`128` edges, `66` empty rows), `f2` (`90` edges, `85` empty rows).

### Key Takeaways (Stage A: 15 Configs × 2 Datasets on Seed 42)
- Raising prototype attraction strongly to $\lambda_p = 0.50$ actively degraded Validation accuracy on both datasets (BANKING77: `87.90%` mean / `88.20%` cls vs `88.50%` LoRA; CLINC150: `95.70%` mean / `95.57%` cls vs `95.87%` LoRA).
- Adding contrastive prototype repulsion (`v2_contrast_cls_*`) did not beat `standard_lora` (BANKING77: `88.30–88.40%`; CLINC150: `95.70–95.83%`).
- Single-seed CLINC150 best came from margin-only Task Graph variants (`task_c2_lm0.10` and `task_c1_lm0.05`, both `96.00%`, `120` errors vs `124` for LoRA).

### Stage B: 3-Seed Confirmation (Seeds 42 / 123 / 456, 10,000-Draw Bootstrap & Family Holm)

| Dataset | Config | Acc Mean ± SD % | F1 Mean ± SD % | 3-Seed Total Err | Task-Graph Nbr Err | vs `standard_lora` Holm $p$ |
|---|---|---:|---:|---:|---:|---:|
| BANKING77 | `standard_lora` | 88.60 ± 0.17 | 88.14 ± 0.21 | 342 | 262 | — |
| BANKING77 | `rnml_v2_orig` | 88.70 ± 0.44 | 88.15 ± 0.65 | 339 | 260 | 1.0000 |
| BANKING77 | `v2_lp0.10_mean` | 88.73 ± 0.40 | 88.22 ± 0.68 | 338 | 259 | 1.0000 |
| BANKING77 | `v2_lp0.10_cls` | **88.83 ± 0.42** | **88.31 ± 0.65** | **335** | **255** | 1.0000 |
| BANKING77 | `task_c2_lm0.25` | 88.63 ± 0.32 | 88.26 ± 0.49 | 341 | 256 | 1.0000 |
| CLINC150 | `standard_lora` | 95.82 ± 0.11 | 95.79 ± 0.11 | 376 | 155 | — |
| CLINC150 | `rnml_v2_orig` | 95.83 ± 0.21 | 95.79 ± 0.21 | 375 | **146** | 1.0000 |
| CLINC150 | `v2_lp0.10_mean` | 95.80 ± 0.21 | 95.76 ± 0.21 | 378 | 151 | 1.0000 |
| CLINC150 | `v2_lp0.10_cls` | 95.79 ± 0.20 | 95.75 ± 0.21 | 379 | 150 | 1.0000 |
| CLINC150 | `task_c2_lm0.25` | **95.88 ± 0.20** | **95.84 ± 0.20** | **371** | 147 | 1.0000 |

- Note on `v2_lp0.10_cls`: beat `rnml_v2_orig` on all 3 BANKING77 seeds (`+0.10 / +0.20 / +0.10 pp`) and achieved the highest cross-dataset average Validation accuracy (`92.31%`), yet **all full-pool Stage B Holm-adjusted $p$-values equal `1.0000`** (min uncorrected McNemar $p = 0.3018$).

---

## 5. Step 4B — `T1-1`: 5-Shot & 10-Shot Controlled Few-Shot Study (84 Runs, Validation Only)

Sources: `CW/COMP4153_CW1/Analysis/phase1_experiments/t1_1_summary.md`, `t1_1_results.json` (exact `repaired` config = `v2_lp0.10_cls`), plus 3-seed pooled McNemar & 24-hypothesis Holm adjustment.

| Dataset | Shot | Method | Acc Mean ± SD % | F1 Mean ± SD % | ΔAcc vs LoRA (pp) | 3-Seed Corr/Reg | Pooled McNemar $p$ | Holm-24 $p$ | Train s (mean) | Peak MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BANKING77 | 5 | `fastfit` | **78.73 ± 1.35** | **78.58 ± 1.44** | **+9.03** | 403/132 | 0.0000 | **0.0000** | 122.5 | 6314.5 |
| BANKING77 | 5 | `setfit` | 73.33 ± 3.04 | 72.60 ± 2.71 | +3.63 | 327/218 | 0.0000 | **0.0001** | 7.1 | 767.2 |
| BANKING77 | 5 | `rnml_v2` | 70.00 ± 3.13 | 69.61 ± 2.84 | +0.30 | 62/53 | 0.4558 | 1.0000 | 34.6 | 1818.9 |
| BANKING77 | 5 | `rnml_v2_repaired` | 70.00 ± 3.05 | 69.60 ± 2.76 | +0.30 | 62/53 | 0.4558 | 1.0000 | 34.6 | 1818.9 |
| BANKING77 | 5 | `rnml_v1` | 69.77 ± 2.38 | 69.15 ± 2.09 | +0.07 | 53/51 | 0.9219 | 1.0000 | 34.4 | 1760.2 |
| BANKING77 | 5 | `lora` | 69.70 ± 3.18 | 69.13 ± 2.77 | 0.00 (ref) | — | — | — | 33.7 | 1760.2 |
| BANKING77 | 5 | `pissa` | 67.57 ± 2.46 | 67.17 ± 2.57 | -2.13 | 90/154 | 0.0001 | **0.0007** | 33.8 | 1760.2 |
| BANKING77 | 10 | `fastfit` | **83.37 ± 0.70** | **83.50 ± 0.90** | **+4.87** | 265/119 | 0.0000 | **0.0000** | 268.8 | 6314.5 |
| BANKING77 | 10 | `setfit` | 79.90 ± 1.30 | 79.58 ± 1.45 | +1.40 | 232/190 | 0.0458 | 0.3842 | 23.6 | 765.2 |
| BANKING77 | 10 | `rnml_v2` | 78.73 ± 1.80 | 78.45 ± 1.79 | +0.23 | 41/34 | 0.4887 | 1.0000 | 64.9 | 1818.9 |
| BANKING77 | 10 | `rnml_v2_repaired` | 78.73 ± 1.88 | 78.41 ± 1.79 | +0.23 | 40/33 | 0.4828 | 1.0000 | 62.4 | 1818.9 |
| BANKING77 | 10 | `lora` | 78.50 ± 1.85 | 78.28 ± 2.08 | 0.00 (ref) | — | — | — | 57.2 | 1760.2 |
| BANKING77 | 10 | `rnml_v1` | 78.47 ± 1.75 | 78.25 ± 1.84 | -0.03 | 31/32 | 1.0000 | 1.0000 | 61.4 | 1760.2 |
| BANKING77 | 10 | `pissa` | 77.57 ± 1.21 | 77.14 ± 1.30 | -0.93 | 75/103 | 0.0427 | 0.3842 | 59.1 | 1760.2 |
| CLINC150 | 5 | `fastfit` | **89.01 ± 0.65** | **88.89 ± 0.61** | **+5.87** | 853/325 | 0.0000 | **0.0000** | 180.4 | 2336.9 |
| CLINC150 | 5 | `setfit` | 84.69 ± 1.03 | 84.04 ± 1.11 | +1.54 | 689/550 | 0.0001 | **0.0010** | 38.3 | 431.6 |
| CLINC150 | 5 | `rnml_v2` | 84.10 ± 0.83 | 83.62 ± 0.95 | **+0.96** | **139/53** | 0.0000 | **0.0000** | 62.4 | 1820.0 |
| CLINC150 | 5 | `rnml_v2_repaired` | 84.08 ± 0.80 | 83.60 ± 0.91 | +0.93 | 138/54 | 0.0000 | **0.0000** | 62.1 | 1820.0 |
| CLINC150 | 5 | `rnml_v1` | 83.72 ± 1.18 | 83.25 ± 1.31 | +0.58 | 104/52 | 0.0000 | **0.0006** | 64.2 | 1761.0 |
| CLINC150 | 5 | `lora` | 83.14 ± 1.12 | 82.57 ± 1.26 | 0.00 (ref) | — | — | — | 64.3 | 1761.0 |
| CLINC150 | 5 | `pissa` | 82.74 ± 1.15 | 82.10 ± 1.33 | -0.40 | 196/232 | 0.0906 | 0.6340 | 60.9 | 1761.0 |
| CLINC150 | 10 | `fastfit` | **91.61 ± 0.18** | **91.45 ± 0.14** | **+3.84** | 614/268 | 0.0000 | **0.0000** | 250.7 | 2393.0 |
| CLINC150 | 10 | `rnml_v2` | 88.40 ± 0.93 | 88.16 ± 0.91 | **+0.63** | **89/32** | 0.0000 | **0.0000** | 89.9 | 1820.0 |
| CLINC150 | 10 | `rnml_v2_repaired` | 88.37 ± 0.98 | 88.13 ± 0.97 | +0.60 | 86/32 | 0.0000 | **0.0000** | 87.6 | 1820.0 |
| CLINC150 | 10 | `rnml_v1` | 88.19 ± 1.04 | 87.94 ± 1.06 | +0.42 | 76/38 | 0.0005 | **0.0052** | 97.1 | 1761.0 |
| CLINC150 | 10 | `lora` | 87.77 ± 1.16 | 87.46 ± 1.24 | 0.00 (ref) | — | — | — | 87.8 | 1761.0 |
| CLINC150 | 10 | `setfit` | 87.00 ± 0.94 | 86.56 ± 1.00 | -0.77 | 473/542 | 0.0328 | 0.3276 | 79.1 | 444.4 |
| CLINC150 | 10 | `pissa` | 86.90 ± 1.21 | 86.67 ± 1.18 | -0.87 | 140/218 | 0.0000 | **0.0006** | 87.9 | 1761.0 |

**Critical Few-Shot Insights**:
1. Under sparse supervision on **CLINC150** (150 intents), both `rnml_v1` and `rnml_v2` deliver statistically significant improvements over matched `lora` on both 5-shot (`+0.58 pp`, Holm $p=0.0006$; **`+0.96 pp`, 139/53, Holm $p<10^{-4}$**) and 10-shot (`+0.42 pp`, Holm $p=0.0052$; **`+0.63 pp`, 89/32, Holm $p<10^{-4}$**), beating `lora` on every seed and overtaking `setfit` at 10-shot (`88.40%` vs `87.00%`).
2. `v2_lp0.10_cls` (`rnml_v2_repaired`) performs virtually identically to `rnml_v2` in few-shot (`70.00%`/`78.73%`/`84.08%`/`88.37%`).
3. `FastFit` leads across all 4 few-shot settings by large margins (`+3.84` to `+9.03 pp` over LoRA, Holm $p < 10^{-4}$) due to contrastive label-name pairing, whereas `PiSSA` consistently underperforms `LoRA` (`-0.40` to `-2.13 pp`).

---

## 6. Step 5 — `T0-3`: Manual 4-Category Error Audit (Validation Only)

Source: `CW/COMP4153_CW1/Analysis/phase1_experiments/manual_error_audit_report.md` (`manual_error_audit.csv`, `manual_error_audit.json`).
Total coded items: **110** error instances (`46` BANKING77 five-method shared + `40` CLINC150 five-method shared + `24` balanced RNML flips) + **20** matched-correct controls.

| Dataset | Fine-grained Discrimination | Semantic Ambiguity | Suspected Annotation Error | Other / Uncertain | Total |
|---|---:|---:|---:|---:|---:|
| BANKING77 Shared (`n=46`) | 21 (45.7%) | 19 (41.3%) | 3 (6.5%) | 3 (6.5%) | 46 |
| CLINC150 Shared (`n=40`) | 11 (27.5%) | 9 (22.5%) | 11 (27.5%) | 9 (22.5%) | 40 |

*Selection-bias disclosure retained explicitly: conditioned on joint failure across all five baselines, not extrapolable to corpus-wide label noise rates.*

---

## 7. Stage-Gate Conclusion Ready for Phase 2 Freeze
1. **Regime-Boundary + Controlled Mechanism-Diagnostic Narrative**: Under full-pool supervision (`8,996` / `14,995` Pool samples), LoRA reaches an upper-bound regime shaped by semantic ambiguity and noisy/overlapping boundaries (`T0-3`), where RNML v1/v2 yields small, non-significant Validation differences (`T1-2`, Holm $p = 1.0000$) and over-weighting prototype attraction ($\lambda_p = 0.50$) actively harms accuracy. Under few-shot sparsity (`T1-1`), however, Task-Graph-guided RNML v2 recovers significant gains over matched LoRA on 150-class CLINC150 (`+0.96 pp` at 5-shot and `+0.63 pp` at 10-shot, Holm $p < 10^{-4}$).
2. **All Phase 1 Verification Gates Passed** -> Ready to freeze Official Test plan and enter **Phase 2**.
