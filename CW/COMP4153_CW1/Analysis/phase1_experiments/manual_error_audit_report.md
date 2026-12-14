# T0-3 Manual 4-Category Error Audit Report

Total manually coded error items: **110** (`86` five-method shared errors + `24` balanced RNML flips), plus **20** matched-correct controls (to document selection bias).

> **Selection-Bias Disclosure**: The 86 five-method shared errors are strictly conditioned on joint failure across all five baselines (`46/1,000` on BANKING77 and `40/3,000` on CLINC150) and therefore over-represent ambiguous, atypical, or potentially mislabelled utterances relative to the full validation splits; they cannot be extrapolated as a population-wide dataset label-error rate. Suspected annotation errors are flagged with textual evidence while retaining official ground-truth labels.

## 1. Shared Five-Method Errors (n = 86: 46 BANKING77 + 40 CLINC150)

| Dataset | Category | Count | Share (%) |
|---|---|---:|---:|
| BANKING77 | Fine-grained Discrimination Error | 21 | 45.7% |
| BANKING77 | Semantic Ambiguity | 19 | 41.3% |
| BANKING77 | Suspected Annotation Error | 3 | 6.5% |
| BANKING77 | Other or Uncertain | 3 | 6.5% |
| **BANKING77 Total** | — | **46** | **100.0%** |
| CLINC150 | Fine-grained Discrimination Error | 11 | 27.5% |
| CLINC150 | Semantic Ambiguity | 9 | 22.5% |
| CLINC150 | Suspected Annotation Error | 11 | 27.5% |
| CLINC150 | Other or Uncertain | 9 | 22.5% |
| **CLINC150 Total** | — | **40** | **100.0%** |

## 2. RNML Flip Sample Audit (n = 24: 12 BANKING77 + 12 CLINC150)

| Dataset | Category | Corrections (n=12) | Regressions (n=12) | Total |
|---|---|---:|---:|---:|
| BANKING77 | Fine-grained Discrimination Error | 6 | 4 | 10 |
| BANKING77 | Semantic Ambiguity | 0 | 2 | 2 |
| CLINC150 | Fine-grained Discrimination Error | 5 | 4 | 9 |
| CLINC150 | Semantic Ambiguity | 1 | 2 | 3 |

## 3. Candidate Representative Examples for Paper Section V-C

| Dataset | Source ID | Group | Utterance | True Intent | Pred / Flip | Category |
|---|---|---|---|---|---|---|
| BANKING77 | `banking77_train_5870` | `shared_error_5methods` | My card wasn't working in a shop | `declined_card_payment` | `card_not_working` | Fine-grained Discrimination Error |
| BANKING77 | `banking77_train_6027` | `shared_error_5methods` | Will my transfer be done soon? | `pending_transfer` | `transfer_timing` | Semantic Ambiguity |
| BANKING77 | `banking77_train_9120` | `shared_error_5methods` | how should i add money to my card | `top_up_by_card_charge` | `supported_cards_and_currencies` | Suspected Annotation Error |
| BANKING77 | `banking77_train_8148` | `rnml_flip_rnml_v2_correction` | I still don't have a card. How do I get one? | `order_physical_card` | `rnml_v2_seed42_correction (lora=card_arrival -> rnml=order_physical_card)` | Fine-grained Discrimination Error |
| BANKING77 | `banking77_train_9775` | `rnml_flip_rnml_v2_correction` | I'm not sure how to complete the identity checks process. | `verify_my_identity` | `rnml_v2_seed42_correction (lora=why_verify_identity -> rnml=verify_my_identity)` | Fine-grained Discrimination Error |
| BANKING77 | `banking77_train_4249` | `rnml_flip_rnml_v1_regression` | Can I get my friends to add money to my account? | `topping_up_by_card` | `rnml_v1_seed42_regression (lora=topping_up_by_card -> rnml=supported_cards_and_currencies)` | Fine-grained Discrimination Error |
| CLINC150 | `clinc_validation_1514` | `shared_error_5methods` | i need to change my account | `change_accent` | `freeze_account` | Suspected Annotation Error |
| CLINC150 | `clinc_validation_497` | `shared_error_5methods` | book room for me and her under the name kendra | `restaurant_reservation` | `book_hotel` | Suspected Annotation Error |
| CLINC150 | `clinc_validation_941` | `shared_error_5methods` | what's the best restaurant in arizona for pizza | `travel_suggestion` | `restaurant_suggestion` | Semantic Ambiguity |
| CLINC150 | `clinc_validation_2306` | `shared_error_5methods` | how much vacation have i earned | `pto_balance` | `pto_used` | Fine-grained Discrimination Error |
| CLINC150 | `clinc_validation_2243` | `rnml_flip_rnml_v2_correction` | whats the procedure to cancel it | `cancel` | `rnml_v2_seed42_correction (lora=cancel_reservation -> rnml=cancel)` | Fine-grained Discrimination Error |
| CLINC150 | `clinc_validation_2617` | `rnml_flip_rnml_v2_regression` | how do you get your visa card rewards | `redeem_rewards` | `rnml_v2_seed42_regression (lora=redeem_rewards -> rnml=rewards_balance)` | Fine-grained Discrimination Error |
