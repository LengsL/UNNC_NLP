# Phase 2 Single-Source-of-Truth Report (Verified 0.0e+00 Discrepancy)

- **Verification**: All 12 notebooks passed `nbformat.validate`, 0 error outputs, 0 `ChatGPT` occurrences, max metric recomputation diff = `0.000e+00`.
- **Estimated Compressed ZIP Size** (all 12 `.ipynb` files): **`37.80 MB`**.

## 1. Official Test Main Results Table (One-Shot Held-Out Evaluation)

| Dataset | Method | Seeds | Val Acc % | Test Acc % | Test Macro-F1 % | Test Errors |
|---|---|---|---:|---:|---:|---:|
| BANKING77 | setfit | 42 | 86.50 | 87.79 | 87.51 | 376 |
| BANKING77 | fastfit | 42 | 88.30 | 89.12 | 89.07 | 335 |
| BANKING77 | cebc | 42 | 83.70 | 85.65 | 85.32 | 442 |
| BANKING77 | lora | 42 | 88.50 | 90.13 | 90.12 | 304 |
| BANKING77 | pissa | 42 | 87.90 | 89.64 | 89.65 | 319 |
| BANKING77 | pissa_fp16 | 42,123,456 | — | 89.64 ± 0.31 | 89.64 ± 0.33 | 957 |
| BANKING77 | full_ft | 42,123,456 | — | 91.50 ± 0.15 | 91.48 ± 0.15 | 785 |
| BANKING77 | standard_lora | 42,123,456 | 88.60 ± 0.17 | 89.92 ± 0.21 | 89.91 ± 0.22 | 931 |
| BANKING77 | standard_margin_control | 42,123,456 | 88.43 ± 0.21 | 90.25 ± 0.18 | 90.24 ± 0.18 | 901 |
| BANKING77 | task_margin_only | 42,123,456 | 88.53 ± 0.40 | 90.21 ± 0.26 | 90.20 ± 0.26 | 905 |
| BANKING77 | rnml_v1 | 42,123,456 | — | 90.15 ± 0.14 | 90.13 ± 0.14 | 910 |
| BANKING77 | rnml_v2 | 42,123,456 | 88.47 ± 0.40 | 90.17 ± 0.25 | 90.16 ± 0.24 | 908 |
| CLINC150 | setfit | 42 | 93.07 | 93.47 | 93.45 | 294 |
| CLINC150 | fastfit | 42 | 94.33 | 94.09 | 94.08 | 266 |
| CLINC150 | cebc | 42 | 92.53 | 90.87 | 90.71 | 411 |
| CLINC150 | lora | 42 | 95.87 | 95.16 | 95.11 | 218 |
| CLINC150 | pissa | 42 | 95.60 | 94.71 | 94.66 | 238 |
| CLINC150 | pissa_fp16 | 42,123,456 | — | 94.84 ± 0.19 | 94.80 ± 0.20 | 696 |
| CLINC150 | full_ft | 42,123,456 | — | 96.10 ± 0.12 | 96.09 ± 0.13 | 526 |
| CLINC150 | standard_lora | 42,123,456 | 95.82 ± 0.11 | 95.01 ± 0.12 | 94.97 ± 0.12 | 673 |
| CLINC150 | standard_margin_control | 42,123,456 | 95.98 ± 0.13 | 95.11 ± 0.19 | 95.07 ± 0.19 | 660 |
| CLINC150 | task_margin_only | 42,123,456 | 95.84 ± 0.22 | 95.04 ± 0.22 | 95.00 ± 0.22 | 670 |
| CLINC150 | rnml_v1 | 42,123,456 | — | 95.08 ± 0.23 | 95.04 ± 0.23 | 664 |
| CLINC150 | rnml_v2 | 42,123,456 | 95.84 ± 0.22 | 95.04 ± 0.23 | 95.00 ± 0.23 | 670 |

## 2. Official Test RNML Factorial Matrix (9 Conditions × 3 Seeds)

| Dataset | Variant | Test Acc Mean ± SD % | Test F1 Mean ± SD % | 3-Seed Err |
|---|---|---:|---:|---:|
| BANKING77 | component_ablation | 90.16 ± 0.27 | 90.16 ± 0.26 | 909 |
| BANKING77 | component_ablation_matched | 90.09 ± 0.18 | 90.07 ± 0.19 | 916 |
| BANKING77 | pissa_fp16 | 89.64 ± 0.31 | 89.64 ± 0.33 | 957 |
| BANKING77 | random_control | 89.99 ± 0.07 | 89.97 ± 0.06 | 925 |
| BANKING77 | rnml_v1 | 90.15 ± 0.14 | 90.13 ± 0.14 | 910 |
| BANKING77 | rnml_v2 | 90.17 ± 0.25 | 90.16 ± 0.24 | 908 |
| BANKING77 | standard_lora | 89.92 ± 0.21 | 89.91 ± 0.22 | 931 |
| BANKING77 | standard_margin_control | 90.25 ± 0.18 | 90.24 ± 0.18 | 901 |
| BANKING77 | task_margin_only | 90.21 ± 0.26 | 90.20 ± 0.26 | 905 |
| BANKING77 | tfidf_prototype | 90.04 ± 0.10 | 90.02 ± 0.10 | 920 |
| CLINC150 | component_ablation | 95.10 ± 0.19 | 95.06 ± 0.19 | 662 |
| CLINC150 | component_ablation_matched | 95.10 ± 0.17 | 95.06 ± 0.17 | 662 |
| CLINC150 | pissa_fp16 | 94.84 ± 0.19 | 94.80 ± 0.20 | 696 |
| CLINC150 | random_control | 95.10 ± 0.17 | 95.05 ± 0.17 | 662 |
| CLINC150 | rnml_v1 | 95.08 ± 0.23 | 95.04 ± 0.23 | 664 |
| CLINC150 | rnml_v2 | 95.04 ± 0.23 | 95.00 ± 0.23 | 670 |
| CLINC150 | standard_lora | 95.01 ± 0.12 | 94.97 ± 0.12 | 673 |
| CLINC150 | standard_margin_control | 95.11 ± 0.19 | 95.07 ± 0.19 | 660 |
| CLINC150 | task_margin_only | 95.04 ± 0.22 | 95.00 ± 0.22 | 670 |
| CLINC150 | tfidf_prototype | 95.09 ± 0.22 | 95.05 ± 0.22 | 663 |

## 3. Official Test Paired Comparisons vs `standard_lora` (Seed 42 Bootstrap 10k & 3-Seed Pooled)

| Dataset | Cand | Scope | ΔAcc pp [95% CI] | C/R | Raw p | Holm p |
|---|---|---|---:|---:|---:|---:|
| BANKING77 | setfit | Seed 42 | -2.34 [-3.34, -1.33] | 94/166 | 0.0000 | 0.0001 |
| BANKING77 | fastfit | Seed 42 | -1.01 [-1.98, -0.06] | 93/124 | 0.0414 | 0.3857 |
| BANKING77 | lora | Seed 42 | +0.00 [+0.00, +0.00] | 0/0 | 1.0000 | 1.0000 |
| BANKING77 | pissa | Seed 42 | -0.49 [-1.01, +0.03] | 26/41 | 0.0864 | 0.6915 |
| BANKING77 | pissa_fp16 | Seed 42 | -0.26 [-0.81, +0.29] | 36/44 | 0.4340 | 1.0000 |
| BANKING77 | full_ft | Seed 42 | +1.20 [+0.42, +2.01] | 95/58 | 0.0035 | 0.0417 |
| BANKING77 | cebc | Seed 42 | -4.48 [-5.75, -3.21] | 128/266 | 0.0000 | 0.0000 |
| BANKING77 | rnml_v1 | Seed 42 | +0.13 [-0.19, +0.45] | 14/10 | 0.5413 | 1.0000 |
| BANKING77 | rnml_v2 | Seed 42 | +0.26 [-0.06, +0.58] | 16/8 | 0.1516 | 0.9095 |
| CLINC150 | setfit | Seed 42 | -1.69 [-2.40, -0.98] | 94/170 | 0.0000 | 0.0001 |
| CLINC150 | fastfit | Seed 42 | -1.07 [-1.69, -0.44] | 79/127 | 0.0010 | 0.0141 |
| CLINC150 | lora | Seed 42 | +0.00 [+0.00, +0.00] | 0/0 | 1.0000 | 1.0000 |
| CLINC150 | pissa | Seed 42 | -0.44 [-0.82, -0.07] | 26/46 | 0.0245 | 0.2691 |
| CLINC150 | pissa_fp16 | Seed 42 | -0.33 [-0.69, +0.02] | 27/42 | 0.0912 | 0.6915 |
| CLINC150 | full_ft | Seed 42 | +0.82 [+0.33, +1.33] | 85/48 | 0.0017 | 0.0220 |
| CLINC150 | cebc | Seed 42 | -4.29 [-5.16, -3.42] | 100/293 | 0.0000 | 0.0000 |
| CLINC150 | rnml_v1 | Seed 42 | +0.18 [+0.04, +0.33] | 10/2 | 0.0386 | 0.3857 |
| CLINC150 | rnml_v2 | Seed 42 | +0.11 [-0.04, +0.27] | 9/4 | 0.2668 | 1.0000 |
| BANKING77 | pissa_fp16 | 3-Seed Pooled | -0.28 | 106/132 | 0.1049 | 0.6295 |
| BANKING77 | full_ft | 3-Seed Pooled | +1.58 | 296/150 | 0.0000 | 0.0000 |
| BANKING77 | standard_margin_control | 3-Seed Pooled | +0.32 | 76/46 | 0.0084 | 0.0754 |
| BANKING77 | task_margin_only | 3-Seed Pooled | +0.28 | 49/23 | 0.0029 | 0.0294 |
| BANKING77 | rnml_v1 | 3-Seed Pooled | +0.23 | 68/47 | 0.0617 | 0.4320 |
| BANKING77 | rnml_v2 | 3-Seed Pooled | +0.25 | 48/25 | 0.0095 | 0.0763 |
| CLINC150 | pissa_fp16 | 3-Seed Pooled | -0.17 | 97/120 | 0.1351 | 0.6496 |
| CLINC150 | full_ft | 3-Seed Pooled | +1.09 | 274/127 | 0.0000 | 0.0000 |
| CLINC150 | standard_margin_control | 3-Seed Pooled | +0.10 | 38/25 | 0.1299 | 0.6496 |
| CLINC150 | task_margin_only | 3-Seed Pooled | +0.02 | 25/22 | 0.7709 | 1.0000 |
| CLINC150 | rnml_v1 | 3-Seed Pooled | +0.07 | 28/19 | 0.2430 | 0.7289 |
| CLINC150 | rnml_v2 | 3-Seed Pooled | +0.02 | 25/22 | 0.7709 | 1.0000 |
