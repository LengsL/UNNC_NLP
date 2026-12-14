# T0-2 + T2-1 + T2-2 Summary (Validation & One-Shot Official Test)

## 1. T0-2 Three-Seed Summary (`pissa` Extra Seeds + `full_ft` RoBERTa-base)

| Dataset | Method | Seeds | Val Acc Mean±SD % | Test Acc Mean±SD % | Test F1 Mean±SD % | Train s (mean) | Params |
|---|---|---|---:|---:|---:|---:|---:|
| BANKING77 | pissa | 42,123,456 | 88.23 ± 0.29 | 89.64 ± 0.31 | 89.64 ± 0.33 | 83.9 | 944,717 |
| BANKING77 | full_ft | 42,123,456 | 90.60 ± 0.46 | 91.50 ± 0.15 | 91.48 ± 0.15 | 151.1 | 124,704,845 |
| CLINC150 | pissa | 42,123,456 | 95.53 ± 0.15 | 94.84 ± 0.19 | 94.80 ± 0.20 | 164.1 | 1,000,854 |
| CLINC150 | full_ft | 42,123,456 | 96.69 ± 0.07 | 96.10 ± 0.12 | 96.09 ± 0.13 | 290.0 | 124,760,982 |

## 2. T2-1 Calibration & CLINC150 OOS (Seed 42, Official Test)

| Dataset | Method | Test ECE (15-bin) | Test NLL | Conf(Err) | OOS AUROC (MSP) | OOS FPR95 (MSP) | OOS AUROC (Energy) |
|---|---|---:|---:|---:|---:|---:|---:|
| BANKING77 | full_ft | 0.1582 | 0.4943 | 0.4962 | nan | nan | nan |
| BANKING77 | pissa | 0.0577 | 0.3875 | 0.5518 | nan | nan | nan |
| BANKING77 | standard_lora | 0.0513 | 0.3732 | 0.5478 | nan | nan | nan |
| BANKING77 | rnml_v1 | 0.0586 | 0.3784 | 0.5407 | nan | nan | nan |
| BANKING77 | rnml_v2 | 0.0588 | 0.3788 | 0.5360 | nan | nan | nan |
| CLINC150 | full_ft | 0.0596 | 0.2359 | 0.5943 | 0.9524 | 0.1880 | 0.9576 |
| CLINC150 | pissa | 0.0166 | 0.1963 | 0.6186 | 0.9460 | 0.2790 | 0.9725 |
| CLINC150 | standard_lora | 0.0175 | 0.1809 | 0.6065 | 0.9483 | 0.2530 | 0.9729 |
| CLINC150 | rnml_v1 | 0.0204 | 0.1869 | 0.6079 | 0.9488 | 0.2420 | 0.9726 |
| CLINC150 | rnml_v2 | 0.0173 | 0.1850 | 0.6040 | 0.9488 | 0.2550 | 0.9730 |

## 3. T2-2 Trained-State Representation Geometry (Seed 42, Official Test)

| Dataset | Method | Pooling | Within-Class Disp | Centroid Own-Hit % | Anisotropy | Task-Nbr Cos Margin |
|---|---|---|---:|---:|---:|---:|
| BANKING77 | full_ft | cls | 0.0862 | 91.62 | 0.0074 | 0.5054 |
| BANKING77 | full_ft | mean | 0.0862 | 91.59 | 0.0186 | 0.4966 |
| BANKING77 | pissa | cls | 0.1832 | 87.11 | 0.2200 | 0.1849 |
| BANKING77 | pissa | mean | 0.1597 | 87.05 | 0.3334 | 0.1456 |
| BANKING77 | standard_lora | cls | 0.1996 | 86.95 | 0.2022 | 0.1864 |
| BANKING77 | standard_lora | mean | 0.1780 | 86.82 | 0.2996 | 0.1529 |
| BANKING77 | rnml_v1 | cls | 0.2013 | 86.79 | 0.2029 | 0.1863 |
| BANKING77 | rnml_v1 | mean | 0.1803 | 86.98 | 0.2965 | 0.1539 |
| BANKING77 | rnml_v2 | cls | 0.1980 | 86.46 | 0.2110 | 0.1830 |
| BANKING77 | rnml_v2 | mean | 0.1792 | 86.85 | 0.3006 | 0.1522 |
| CLINC150 | full_ft | cls | 0.0483 | 96.02 | 0.0051 | 0.7060 |
| CLINC150 | full_ft | mean | 0.0471 | 96.07 | 0.0411 | 0.6828 |
| CLINC150 | pissa | cls | 0.1436 | 93.64 | 0.1925 | 0.2963 |
| CLINC150 | pissa | mean | 0.1351 | 93.60 | 0.2534 | 0.2656 |
| CLINC150 | standard_lora | cls | 0.1565 | 94.00 | 0.1801 | 0.2872 |
| CLINC150 | standard_lora | mean | 0.1460 | 94.02 | 0.2529 | 0.2511 |
| CLINC150 | rnml_v1 | cls | 0.1573 | 93.82 | 0.1825 | 0.2857 |
| CLINC150 | rnml_v1 | mean | 0.1470 | 93.87 | 0.2567 | 0.2487 |
| CLINC150 | rnml_v2 | cls | 0.1569 | 93.84 | 0.1844 | 0.2844 |
| CLINC150 | rnml_v2 | mean | 0.1461 | 93.93 | 0.2593 | 0.2478 |
