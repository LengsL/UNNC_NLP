"""T0-3 Manual 4-Category Error Audit: 86 five-method shared errors + 24 RNML flips + 20 matched-correct controls."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
IN_PATH = OUT_DIR / "extracted_error_samples.json"
OUT_JSON = OUT_DIR / "manual_error_audit.json"
OUT_CSV = OUT_DIR / "manual_error_audit.csv"
OUT_MD = OUT_DIR / "manual_error_audit_report.md"

VALID_CATS = (
    "Fine-grained Discrimination Error",
    "Semantic Ambiguity",
    "Suspected Annotation Error",
    "Other or Uncertain",
)

# Individual utterance-grounded audit coding keyed by source_id.
# Categories strictly follow research.txt:
#   - Fine-grained Discrimination Error
#   - Semantic Ambiguity
#   - Suspected Annotation Error
#   - Other or Uncertain
AUDIT_MAP = {
    # ================= BANKING77: 46 Five-Method Shared Errors =================
    "banking77_train_6110": (
        "Semantic Ambiguity",
        "'Why is the transaction not posting?' omits whether it is pending on the sender's side (pending_transfer) or missing at the recipient (transfer_not_received_by_recipient).",
    ),
    "banking77_train_1600": (
        "Semantic Ambiguity",
        "'I am 16 ... can I deposit my checks' simultaneously queries age eligibility (age_limit) and cheque deposit capability (top_up_by_cash_or_cheque).",
    ),
    "banking77_train_7377": (
        "Fine-grained Discrimination Error",
        "Asks about opening an account and receiving/transferring money ('receiving_money' vs 'transfer_into_account'); models conflate inbound transfer mechanics with receiving_money.",
    ),
    "banking77_train_6027": (
        "Semantic Ambiguity",
        "'Will my transfer be done soon?' could equally request processing ETA (transfer_timing) or status of a stuck transfer (pending_transfer).",
    ),
    "banking77_train_6073": (
        "Fine-grained Discrimination Error",
        "User cannot see money transferred to them; models confuse pending_transfer with post-transfer ledger delay (balance_not_updated_after_bank_transfer) or recipient non-receipt.",
    ),
    "banking77_train_4727": (
        "Semantic Ambiguity",
        "'what is this charge i didnt do it' does not specify card vs direct debit, making card_payment_not_recognised indistinguishable from direct_debit_payment_not_recognised.",
    ),
    "banking77_train_3813": (
        "Fine-grained Discrimination Error",
        "'first step ... for being able to access my account' maps to identity verification onboarding (why_verify_identity) rather than credential recovery (passcode_forgotten).",
    ),
    "banking77_train_2790": (
        "Semantic Ambiguity",
        "'How come my money hasn't shown up yet?' lacks channel context (recipient bank transfer vs cheque/cash deposit), overlapping transfer_not_received_by_recipient and balance_not_updated_*.",
    ),
    "banking77_train_8780": (
        "Semantic Ambiguity",
        "'When will my transfer process?' asks a timing question that overlaps transfer_timing and balance_not_updated_after_bank_transfer without mentioning missing balance.",
    ),
    "banking77_train_9266": (
        "Suspected Annotation Error",
        "'Tell me how to renew my new card?' asks about renewal/expiry rather than activation (activate_my_card), likely mislabelled or phrased atypically.",
    ),
    "banking77_train_823": (
        "Fine-grained Discrimination Error",
        "Charged despite failing to withdraw cash at ATM; models predict declined_cash_withdrawal or cash_withdrawal_charge instead of pending_cash_withdrawal hold.",
    ),
    "banking77_train_7985": (
        "Fine-grained Discrimination Error",
        "'payment options for topping off my account' is a general top-up query assigned to top_up_by_cash_or_cheque while models pick card/currency top-up classes.",
    ),
    "banking77_train_3195": (
        "Semantic Ambiguity",
        "'Why won't my top up go through?' lacks evidence distinguishing top_up_reverted from top_up_failed.",
    ),
    "banking77_train_8412": (
        "Other or Uncertain",
        "Underspecified 'how do the cards work?' gives no cue for disposable virtual cards (get_disposable_virtual_card) over general card intents.",
    ),
    "banking77_train_5870": (
        "Fine-grained Discrimination Error",
        "'card wasn't working in a shop' describes a point-of-sale decline (declined_card_payment), but all five models default to generic card_not_working.",
    ),
    "banking77_train_8421": (
        "Fine-grained Discrimination Error",
        "'procedure for depositing a virtual card' targets disposable virtual card creation (get_disposable_virtual_card) vs standard getting_virtual_card.",
    ),
    "banking77_train_5581": (
        "Fine-grained Discrimination Error",
        "Transfers continuously failing despite correct details; declined_transfer vs failed_transfer represent near-synonymous taxonomy classes.",
    ),
    "banking77_train_4974": (
        "Other or Uncertain",
        "'Is my card actually working? It's the first time I tried using it' omits ATM context entirely, giving no textual cue for declined_cash_withdrawal over card_not_working.",
    ),
    "banking77_train_8168": (
        "Fine-grained Discrimination Error",
        "Asks if a virtual card works for memberships (virtual_card_not_working vs getting_virtual_card / disposable_card_limits).",
    ),
    "banking77_train_2722": (
        "Semantic Ambiguity",
        "'How long will it take for my transfer to arrive?' naturally fits transfer_timing as strongly as transfer_not_received_by_recipient.",
    ),
    "banking77_train_7567": (
        "Fine-grained Discrimination Error",
        "'link my bank to my top up account' describes bank transfer funding (transfer_into_account) rather than topping_up_by_card.",
    ),
    "banking77_train_1904": (
        "Suspected Annotation Error",
        "'Does it cost me to add cash?' concerns cash top-up fees, yet ground truth is top_up_by_bank_transfer_charge.",
    ),
    "banking77_train_2524": (
        "Fine-grained Discrimination Error",
        "Long holiday scenario mentioning currency exchange and a fee; models latch onto exchange_charge instead of card_payment_fee_charged.",
    ),
    "banking77_train_2968": (
        "Semantic Ambiguity",
        "'Which currencies do you work with?' asks solely about supported currencies (fiat_currency_support vs supported_cards_and_currencies).",
    ),
    "banking77_train_8317": (
        "Fine-grained Discrimination Error",
        "Withdrew money abroad and received wrong amount; models miss the foreign-exchange cue ('abroad') linking to wrong_exchange_rate_for_cash_withdrawal.",
    ),
    "banking77_train_7297": (
        "Semantic Ambiguity",
        "'extra charge fee on my account' omits whether the fee came from a transfer (transfer_fee_charged) or card payment (card_payment_fee_charged).",
    ),
    "banking77_train_4800": (
        "Semantic Ambiguity",
        "'account been charged a payment for something I didn't make' gives no cue separating direct_debit_payment_not_recognised from card_payment_not_recognised.",
    ),
    "banking77_train_2735": (
        "Semantic Ambiguity",
        "'When are you going to transfer the money?' naturally queries transfer_timing while labelled transfer_not_received_by_recipient.",
    ),
    "banking77_train_1024": (
        "Semantic Ambiguity",
        "Combines lost-in-mail worry (card_arrival) with 'How long does it usually take to arrive?' (card_delivery_estimate).",
    ),
    "banking77_train_833": (
        "Semantic Ambiguity",
        "'Explain pending transactions.' has no ATM/cash cue, so pending_card_payment and pending_cash_withdrawal are indistinguishable.",
    ),
    "banking77_train_1411": (
        "Fine-grained Discrimination Error",
        "Asks how to make money usable in another country (exchange_via_app), confused with fiat_currency_support / country_support.",
    ),
    "banking77_train_8839": (
        "Semantic Ambiguity",
        "'unauthorized transactions in the app' omits ATM cash withdrawal context, overlapping cash_withdrawal_not_recognised and card_payment_not_recognised.",
    ),
    "banking77_train_6043": (
        "Semantic Ambiguity",
        "'How long will the transfer take?' directly matches transfer_timing as well as pending_transfer.",
    ),
    "banking77_train_5198": (
        "Fine-grained Discrimination Error",
        "'Why didn't my payment process' is labelled pending_card_payment, whereas models predict declined_card_payment due to 'didn't process'.",
    ),
    "banking77_train_2914": (
        "Semantic Ambiguity",
        "'Which currencies do you handle?' omits cards, overlapping fiat_currency_support and supported_cards_and_currencies.",
    ),
    "banking77_train_7623": (
        "Fine-grained Discrimination Error",
        "'What currencies can I use to top up my account?' is labelled transfer_into_account, while models predict supported_cards_and_currencies.",
    ),
    "banking77_train_9120": (
        "Suspected Annotation Error",
        "'how should i add money to my card' asks how to top up, not about fees (top_up_by_card_charge vs topping_up_by_card).",
    ),
    "banking77_train_4271": (
        "Fine-grained Discrimination Error",
        "'Why can't I see the top up I made?' is labelled topping_up_by_card, whereas all five models predict pending_top_up.",
    ),
    "banking77_train_1276": (
        "Semantic Ambiguity",
        "'card was declined' while eating out is labelled card_not_working, though declined_card_payment is equally or more specific.",
    ),
    "banking77_train_233": (
        "Fine-grained Discrimination Error",
        "'Where do I scan my card?' refers to card_linking in-app, which models misclassify as card_acceptance or card_arrival.",
    ),
    "banking77_train_2723": (
        "Fine-grained Discrimination Error",
        "'Why did the funds not transfer to another recipient?' maps to transfer_not_received_by_recipient vs beneficiary_not_allowed / failed_transfer (note RNML v1 corrected this!).",
    ),
    "banking77_train_5176": (
        "Semantic Ambiguity",
        "Two-word utterance 'pending transaction?' could be pending_card_payment or pending_transfer.",
    ),
    "banking77_train_5066": (
        "Fine-grained Discrimination Error",
        "'entered the correct pin but still couldn't get funds' is declined_cash_withdrawal; models over-index on 'pin' -> pin_blocked.",
    ),
    "banking77_train_6544": (
        "Other or Uncertain",
        "'how do i track the moeney' (with typo) lacks source-of-funds context for verify_source_of_funds; models default to tracking card arrival.",
    ),
    "banking77_train_7485": (
        "Fine-grained Discrimination Error",
        "Long utterance insisting info is correct and money is there; models predict beneficiary_not_allowed instead of failed_transfer.",
    ),
    "banking77_train_9295": (
        "Fine-grained Discrimination Error",
        "'got a new card how do I get it to start working?' is card activation (activate_my_card), confused with card_not_working.",
    ),

    # ================= CLINC150: 40 Five-Method Shared Errors =================
    "clinc_validation_98": (
        "Other or Uncertain",
        "Philosophical phrasing 'do you think we have a higher calling' is an unusual paraphrase of meaning_of_life without standard keywords.",
    ),
    "clinc_validation_258": (
        "Semantic Ambiguity",
        "'what is my pay' plausibly asks salary amount (income) rather than pay schedule (payday).",
    ),
    "clinc_validation_389": (
        "Suspected Annotation Error",
        "'let me know when you were made' asks a temporal/origin question ('who_made_you' / 'how_old_are_you'), not geographical origin (where_are_you_from).",
    ),
    "clinc_validation_405": (
        "Fine-grained Discrimination Error",
        "'out of cleaning supplies, remind me on my list' targets shopping_list_update, confused with todo_list / todo_list_update due to 'remind me on my list'.",
    ),
    "clinc_validation_490": (
        "Fine-grained Discrimination Error",
        "'what reservations are available for 3 people at the xenophobe' is a booking query (restaurant_reservation) confused with accept_reservations (whether venue takes reservations).",
    ),
    "clinc_validation_497": (
        "Suspected Annotation Error",
        "'book room for me and her under the name kendra' explicitly says 'book room' (book_hotel), yet is labelled restaurant_reservation.",
    ),
    "clinc_validation_498": (
        "Suspected Annotation Error",
        "'allow me to turn on the lights' is an unambiguous smart_home command mislabelled as restaurant_reservation.",
    ),
    "clinc_validation_505": (
        "Other or Uncertain",
        "Corrupted/nonsensical utterance 'can i get beer within my deposit account' is labelled balance.",
    ),
    "clinc_validation_685": (
        "Semantic Ambiguity",
        "'how much money have i spent on restaurants' equally fits spending_history and transactions.",
    ),
    "clinc_validation_781": (
        "Semantic Ambiguity",
        "'what's the status of my vacation days' overlaps pto_request_status and pto_balance.",
    ),
    "clinc_validation_821": (
        "Fine-grained Discrimination Error",
        "Asks for credit card recommendations with good rewards (new_card); models latch onto 'rewards points' -> redeem_rewards / rewards_balance.",
    ),
    "clinc_validation_825": (
        "Fine-grained Discrimination Error",
        "Asks about the credit card application process (new_card), confused with checking an existing application_status.",
    ),
    "clinc_validation_870": (
        "Other or Uncertain",
        "Single-word 'what' is severely underspecified; models guess greeting / what_can_i_ask_you instead of repeat.",
    ),
    "clinc_validation_925": (
        "Suspected Annotation Error",
        "Single word 'facts' (slang agreement -> yes) looks identical to fun_fact request without conversational context.",
    ),
    "clinc_validation_941": (
        "Semantic Ambiguity",
        "'best restaurant in arizona for pizza' naturally fits restaurant_suggestion at least as strongly as travel_suggestion.",
    ),
    "clinc_validation_943": (
        "Fine-grained Discrimination Error",
        "Asks whether Arizona has bike routes (travel_suggestion), confused with turn-by-turn directions.",
    ),
    "clinc_validation_1010": (
        "Suspected Annotation Error",
        "'what does my running list of stuff to do list' explicitly queries todo_list, yet is labelled reminder.",
    ),
    "clinc_validation_1011": (
        "Suspected Annotation Error",
        "'what is on my to do list' explicitly queries todo_list, yet is labelled reminder.",
    ),
    "clinc_validation_1012": (
        "Semantic Ambiguity",
        "'what is my plan for the day' could belong to calendar, todo_list, or reminder.",
    ),
    "clinc_validation_1253": (
        "Fine-grained Discrimination Error",
        "Asks to reschedule an oil change (schedule_maintenance); models latch onto 'oil change' + 'date' -> oil_change_when.",
    ),
    "clinc_validation_1513": (
        "Suspected Annotation Error",
        "'help me change my account' asks about banking/account changes (or speech-to-text corruption of 'accent'), mislabelled change_accent.",
    ),
    "clinc_validation_1514": (
        "Suspected Annotation Error",
        "'i need to change my account' appears to be a systematic 'account'/'accent' labelling error under change_accent.",
    ),
    "clinc_validation_1515": (
        "Suspected Annotation Error",
        "'i need to switch accounts' clearly refers to switching accounts (transfer/account), mislabelled change_accent.",
    ),
    "clinc_validation_1516": (
        "Suspected Annotation Error",
        "'please change my account to another one' clearly refers to accounts rather than voice accent (change_accent).",
    ),
    "clinc_validation_1704": (
        "Other or Uncertain",
        "Typo-heavy 'socker conveters' ('socket converters') disrupts lexical & semantic matching for plug_type.",
    ),
    "clinc_validation_2000": (
        "Fine-grained Discrimination Error",
        "Asks when new tires were installed (last_maintenance); models match 'tires' -> tire_change.",
    ),
    "clinc_validation_2014": (
        "Fine-grained Discrimination Error",
        "Past-tense 'when did i change my oil' is last_maintenance, whereas models match 'oil' -> oil_change_when (next oil change).",
    ),
    "clinc_validation_2142": (
        "Suspected Annotation Error",
        "'you need all five answers' bears no semantic relation to current_location.",
    ),
    "clinc_validation_2152": (
        "Semantic Ambiguity",
        "'what is this place' is vague between current_location and where_are_you_from / restaurant_suggestion.",
    ),
    "clinc_validation_2306": (
        "Fine-grained Discrimination Error",
        "'how much vacation have i earned' (pto_balance) is confused with pto_used due to high lexical overlap around 'vacation'.",
    ),
    "clinc_validation_2550": (
        "Other or Uncertain",
        "Informal/profane 'let carl know that he sucks' (text message intent) triggers conversational/sentiment distractors (thank_you/greeting).",
    ),
    "clinc_validation_2553": (
        "Other or Uncertain",
        "'inform carl that he is an awful human being' (text message) triggers refusal/bot/joke classes instead of text.",
    ),
    "clinc_validation_2568": (
        "Semantic Ambiguity",
        "'how much do i have to pay on taxes and cable' combines taxes with a utility bill (bill_balance).",
    ),
    "clinc_validation_2622": (
        "Other or Uncertain",
        "Song title 'satisfaction' in 'i want to hear satisfaction' is misread as user sentiment ('thank_you') rather than play_music.",
    ),
    "clinc_validation_2693": (
        "Other or Uncertain",
        "Colloquial idiom 'on e' (empty fuel tank -> gas) is too terse/idiomatic for closed-set models without context.",
    ),
    "clinc_validation_2709": (
        "Fine-grained Discrimination Error",
        "Colloquial 'when will my card go rotten' refers to expiration_date, confused with replacement_card_duration.",
    ),
    "clinc_validation_2715": (
        "Semantic Ambiguity",
        "'when do i need a new credit card' could mean expiration_date or replacement_card_duration.",
    ),
    "clinc_validation_2900": (
        "Semantic Ambiguity",
        "'what's my income before taxes' explicitly mentions both income and taxes.",
    ),
    "clinc_validation_2939": (
        "Other or Uncertain",
        "Slang + typo + product name 'aquire me them kyrie 4s' (order) lacks standard shopping verbs.",
    ),
    "clinc_validation_2949": (
        "Fine-grained Discrimination Error",
        "'what does my commute look like' queries traffic conditions, confused with commute distance/mpg.",
    ),

    # ================= BANKING77: 12 RNML Flips =================
    "banking77_train_704": (
        "Fine-grained Discrimination Error",
        "RNML v1 correction: 'charged extra on my app' is extra_charge_on_statement; v1 separates it from neighbor card_payment_fee_charged.",
    ),
    "banking77_train_7042": (
        "Fine-grained Discrimination Error",
        "RNML v1 correction: error message blocking a previously working transfer is beneficiary_not_allowed rather than failed_transfer.",
    ),
    "banking77_train_5732": (
        "Fine-grained Discrimination Error",
        "RNML v1/v2 correction (seed 123): week-long seller refund delay is Refund_not_showing_up rather than reverted_card_payment?.",
    ),
    "banking77_train_4249": (
        "Fine-grained Discrimination Error",
        "RNML v1 regression: margin pressure against TF-IDF neighbors pushed topping_up_by_card into supported_cards_and_currencies.",
    ),
    "banking77_train_6878": (
        "Semantic Ambiguity",
        "RNML v1/v2 regression: short 'My payment was stopped' blurs reverted_card_payment? and declined_card_payment.",
    ),
    "banking77_train_2367": (
        "Fine-grained Discrimination Error",
        "RNML v1 regression: 'It didn't give me my cash' (wrong_amount_of_cash_received) flipped to neighbor declined_cash_withdrawal.",
    ),
    "banking77_train_8148": (
        "Fine-grained Discrimination Error",
        "RNML v2 correction: 'still don't have a card. How do I get one?' correctly recovered order_physical_card over card_arrival.",
    ),
    "banking77_train_9775": (
        "Fine-grained Discrimination Error",
        "RNML v2 correction: 'how to complete the identity checks' correctly separated verify_my_identity from why_verify_identity.",
    ),
    "banking77_train_768": (
        "Fine-grained Discrimination Error",
        "RNML v2 correction (seed 123): ATM machine stuck in processing correctly recovered pending_cash_withdrawal over transfer_not_received_by_recipient.",
    ),
    "banking77_train_1378": (
        "Fine-grained Discrimination Error",
        "RNML v2 regression (seed 123): 'Is currency exchange possible?' pushed from exchange_via_app into neighbor fiat_currency_support.",
    ),
    "banking77_train_5680": (
        "Semantic Ambiguity",
        "RNML v2 regression: terse 'I need my refund' lacks cues separating Refund_not_showing_up from request_refund.",
    ),
    "banking77_train_8139": (
        "Fine-grained Discrimination Error",
        "RNML v2 regression: 'What do I need to do in order to get a new card?' flipped from order_physical_card to card_about_to_expire.",
    ),

    # ================= CLINC150: 12 RNML Flips =================
    "clinc_validation_261": (
        "Fine-grained Discrimination Error",
        "RNML v1 correction (seed 123): 'duration it takes to get a new cc' recovered replacement_card_duration from LoRA's off-domain food_last error.",
    ),
    "clinc_validation_1124": (
        "Fine-grained Discrimination Error",
        "RNML v1 correction: 'appointments ... tomorrow after 1:00pm' separated calendar from neighbor meeting_schedule.",
    ),
    "clinc_validation_1381": (
        "Semantic Ambiguity",
        "RNML v1 correction: 'set a reminder for me to request time off' spans reminder_update and pto_request; RNML recovered the annotated reminder_update.",
    ),
    "clinc_validation_1395": (
        "Fine-grained Discrimination Error",
        "RNML v1 regression (seed 123): 'don't let me forget to check the steak' slipped from reminder_update into neighbor reminder.",
    ),
    "clinc_validation_1394": (
        "Semantic Ambiguity",
        "RNML v1/v2 regression: 'put steaks on the grill remind me to check them at the right time' overlaps reminder_update and cook_time.",
    ),
    "clinc_validation_1696": (
        "Fine-grained Discrimination Error",
        "RNML v1/v2 regression: typo 'octaine' caused gas_type to slip into spurious nutrition_info.",
    ),
    "clinc_validation_2243": (
        "Fine-grained Discrimination Error",
        "RNML v2 correction: 'procedure to cancel it' recovered generic cancel over specific cancel_reservation.",
    ),
    "clinc_validation_2354": (
        "Fine-grained Discrimination Error",
        "RNML v2 correction: 'spell doctor' recovered spelling from LoRA's spurious repeat prediction.",
    ),
    "clinc_validation_66": (
        "Fine-grained Discrimination Error",
        "RNML v2 correction: 'define erection for me' recovered definition over LoRA's maybe.",
    ),
    "clinc_validation_2617": (
        "Fine-grained Discrimination Error",
        "RNML v2 regression: 'how do you get your visa card rewards' slipped from redeem_rewards into neighbor rewards_balance.",
    ),
    "clinc_validation_1538": (
        "Semantic Ambiguity",
        "RNML v2 regression (seed 123): 'earned income form for paying taxes' overlaps w2 and taxes.",
    ),
    "clinc_validation_179": (
        "Fine-grained Discrimination Error",
        "RNML v2 regression (seed 123): 'vacation request that i need made' slipped from pto_request into neighbor pto_request_status.",
    ),
}


def main():
    rows = json.loads(IN_PATH.read_text(encoding="utf-8"))
    coded_rows = []
    controls = []
    for r in rows:
        sid = r["source_id"]
        if r["sample_group"] == "matched_correct_control":
            r_out = dict(r, error_category="N/A (Matched Correct Control)", audit_rationale="All five baseline methods predicted true_intent correctly.")
            controls.append(r_out)
            continue
        assert sid in AUDIT_MAP, f"Missing audit coding for {sid}"
        cat, rationale = AUDIT_MAP[sid]
        assert cat in VALID_CATS, f"Invalid category {cat}"
        r_out = dict(r, error_category=cat, audit_rationale=rationale)
        coded_rows.append(r_out)

    all_out = coded_rows + controls
    OUT_JSON.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(all_out).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # Build summary report
    df = pd.DataFrame(coded_rows)
    shared = df[df["sample_group"] == "shared_error_5methods"]
    flips = df[df["sample_group"] != "shared_error_5methods"]
    assert len(shared) == 86 and len(flips) == 24

    md = [
        "# T0-3 Manual 4-Category Error Audit Report\n",
        f"Total manually coded error items: **{len(df)}** (`{len(shared)}` five-method shared errors + `{len(flips)}` balanced RNML flips), plus **{len(controls)}** matched-correct controls (to document selection bias).\n",
        "> **Selection-Bias Disclosure**: The 86 five-method shared errors are strictly conditioned on joint failure across all five baselines (`46/1,000` on BANKING77 and `40/3,000` on CLINC150) and therefore over-represent ambiguous, atypical, or potentially mislabelled utterances relative to the full validation splits; they cannot be extrapolated as a population-wide dataset label-error rate. Suspected annotation errors are flagged with textual evidence while retaining official ground-truth labels.\n",
        "## 1. Shared Five-Method Errors (n = 86: 46 BANKING77 + 40 CLINC150)\n",
        "| Dataset | Category | Count | Share (%) |",
        "|---|---|---:|---:|",
    ]
    for ds in ("BANKING77", "CLINC150"):
        sub = shared[shared["dataset"] == ds]
        counts = Counter(sub["error_category"])
        for cat in VALID_CATS:
            c = counts[cat]
            md.append(f"| {ds} | {cat} | {c} | {100.0 * c / len(sub):.1f}% |")
        md.append(f"| **{ds} Total** | — | **{len(sub)}** | **100.0%** |")

    md.append("\n## 2. RNML Flip Sample Audit (n = 24: 12 BANKING77 + 12 CLINC150)\n")
    md.append("| Dataset | Category | Corrections (n=12) | Regressions (n=12) | Total |")
    md.append("|---|---|---:|---:|---:|")
    for ds in ("BANKING77", "CLINC150"):
        sub = flips[flips["dataset"] == ds]
        corr = sub[sub["sample_group"].str.contains("correction")]
        reg = sub[sub["sample_group"].str.contains("regression")]
        for cat in VALID_CATS:
            cc = int((corr["error_category"] == cat).sum())
            rc = int((reg["error_category"] == cat).sum())
            if cc + rc > 0:
                md.append(f"| {ds} | {cat} | {cc} | {rc} | {cc + rc} |")

    md.append("\n## 3. Candidate Representative Examples for Paper Section V-C\n")
    rep_ids = [
        "banking77_train_5870", "banking77_train_6027", "banking77_train_9120",
        "banking77_train_8148", "banking77_train_9775", "banking77_train_4249",
        "clinc_validation_1514", "clinc_validation_497", "clinc_validation_941",
        "clinc_validation_2306", "clinc_validation_2243", "clinc_validation_2617",
    ]
    md.append("| Dataset | Source ID | Group | Utterance | True Intent | Pred / Flip | Category |")
    md.append("|---|---|---|---|---|---|---|")
    by_sid = {r["source_id"]: r for r in coded_rows}
    for sid in rep_ids:
        r = by_sid[sid]
        pred_info = r["LoRA_pred"] if r["sample_group"] == "shared_error_5methods" else r["flip_type"]
        md.append(f"| {r['dataset']} | `{sid}` | `{r['sample_group']}` | {r['text']} | `{r['true_intent']}` | `{pred_info}` | {r['error_category']} |")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Audit complete: wrote {OUT_JSON}, {OUT_CSV}, and {OUT_MD}")


if __name__ == "__main__":
    main()
