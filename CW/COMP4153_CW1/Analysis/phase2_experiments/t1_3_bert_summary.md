# T1-3 Second Backbone Summary (`bert-base-uncased`)

## Graph Stats
```json
{
  "banking77": {
    "oof_acc": 0.26734104046242774,
    "edges": 381,
    "empty_rows": 0,
    "sha256": "a6ca241637a414a02be447785eb99dfa60738ed99524b0b2e03a641ab4f3aab1"
  },
  "clinc150": {
    "oof_acc": 0.5707235745248416,
    "edges": 710,
    "empty_rows": 0,
    "sha256": "29500818e2e6b0c4117ebea358dc6c1fb60b2730c2a2ba64df2901484036fed7"
  }
}
```


## BANKING77 3-Seed Results (`bert-base-uncased`)

| Method | Val Acc Mean±SD % | Test Acc Mean±SD % | Test F1 Mean±SD % | Test Err (3-seed) | Task-Nbr Err | Pooled ΔAcc vs LoRA (pp) | Pooled Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard_lora | 48.13 ± 3.68 | 46.17 ± 3.89 | 41.38 ± 4.11 | 4974 | 2854 | 0.00 (ref) | — |
| rnml_v1 | 47.27 ± 1.72 | 45.50 ± 1.75 | 40.64 ± 2.14 | 5036 | 2922 | -0.67 | 0.1184 |
| rnml_v2 | 50.13 ± 3.11 | 48.30 ± 3.42 | 43.93 ± 4.04 | 4777 | 1853 | +2.13 | 0.0000 |

## CLINC150 3-Seed Results (`bert-base-uncased`)

| Method | Val Acc Mean±SD % | Test Acc Mean±SD % | Test F1 Mean±SD % | Test Err (3-seed) | Task-Nbr Err | Pooled ΔAcc vs LoRA (pp) | Pooled Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard_lora | 69.78 ± 1.48 | 69.64 ± 1.26 | 67.61 ± 1.45 | 4098 | 2105 | 0.00 (ref) | — |
| rnml_v1 | 69.44 ± 1.30 | 69.72 ± 1.05 | 67.68 ± 1.21 | 4088 | 2036 | +0.07 | 0.8281 |
| rnml_v2 | 70.73 ± 1.42 | 70.71 ± 0.71 | 68.86 ± 0.71 | 3954 | 1625 | +1.07 | 0.0010 |
