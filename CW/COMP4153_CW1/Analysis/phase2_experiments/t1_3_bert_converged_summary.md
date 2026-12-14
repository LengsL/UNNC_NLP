# T1-3b Converged Second Backbone Summary (`bert-base-uncased`, 6 epochs, lr=0.0003, classifier+pooler)

## Graph Stats
```json
{
  "banking77": {
    "oof_acc": 0.9020675855935971,
    "edges": 323,
    "empty_rows": 0,
    "sha256": "b78b64c35abb93233482230127d970404cb6bb741542e4c98e1f532eef92d1db"
  },
  "clinc150": {
    "oof_acc": 0.9727242414138046,
    "edges": 307,
    "empty_rows": 24,
    "sha256": "57942c20dcfe0f4d7d7702d9421c7c470cb05f1e1f368439999a0506a28e6d61"
  }
}
```


## BANKING77 3-Seed Results (`bert-base-uncased` converged)

| Method | Val Acc Mean±SD % | Test Acc Mean±SD % | Test F1 Mean±SD % | Test Err (3-seed) | Task-Nbr Err | Pooled ΔAcc vs LoRA (pp) | Pooled Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard_lora | 90.73 ± 0.31 | 91.81 ± 0.20 | 91.80 ± 0.19 | 757 | 520 | 0.00 (ref) | — |
| rnml_v1 | 90.47 ± 0.50 | 91.82 ± 0.26 | 91.81 ± 0.26 | 756 | 522 | +0.01 | 1.0000 |
| rnml_v2 | 90.77 ± 0.38 | 91.86 ± 0.27 | 91.85 ± 0.27 | 752 | 507 | +0.05 | 1.0000 |

## CLINC150 3-Seed Results (`bert-base-uncased` converged)

| Method | Val Acc Mean±SD % | Test Acc Mean±SD % | Test F1 Mean±SD % | Test Err (3-seed) | Task-Nbr Err | Pooled ΔAcc vs LoRA (pp) | Pooled Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard_lora | 97.03 ± 0.23 | 96.28 ± 0.09 | 96.28 ± 0.09 | 502 | 202 | 0.00 (ref) | — |
| rnml_v1 | 96.94 ± 0.15 | 96.26 ± 0.13 | 96.25 ± 0.13 | 505 | 202 | -0.02 | 1.0000 |
| rnml_v2 | 97.00 ± 0.13 | 96.24 ± 0.11 | 96.23 ± 0.11 | 507 | 210 | -0.04 | 1.0000 |
