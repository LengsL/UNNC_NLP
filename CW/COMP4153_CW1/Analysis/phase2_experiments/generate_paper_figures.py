"""Step 3.2: Generate all publication vector PDF figures (fig01-fig03 + app01-app12) and extract notebook resource table."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import MaxNLocator
import nbformat
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "CW" / "COMP4153_CW1" / "notebooks"
P1_DIR = ROOT / "CW" / "COMP4153_CW1" / "Analysis" / "phase1_experiments"
P2_DIR = Path(__file__).resolve().parent
FIG_DIR = ROOT / "CW" / "RNML_IEEE_Outline" / "RNML_IEEE_Outline" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NB_ORDER = [
    "01_SetFit_banking77.ipynb",
    "02_SetFit_clinc150.ipynb",
    "03_FastFit_banking77.ipynb",
    "04_FastFit_clinc150.ipynb",
    "05_LoRA_banking77.ipynb",
    "06_LoRA_clinc150.ipynb",
    "07_PiSSA_banking77.ipynb",
    "08_PiSSA_clinc150.ipynb",
    "09_CEBC_banking77.ipynb",
    "10_CEBC_clinc150.ipynb",
    "11_RNML_banking77.ipynb",
    "12_RNML_clinc150.ipynb",
]

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_SKY = "#56B4E9"
OI_ORANGE = "#D55E00"
OI_PURPLE = "#7A5195"
OI_DARK = "#111827"
OI_SLATE = "#475569"
OI_GRAY = "#94A3B8"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 8.6,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def parse_html_kv_or_wide(html_str: str) -> dict:
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html_str, flags=re.S)
    if len(rows) < 2:
        return {}
    headers = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", h)).strip() for h in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", rows[0], flags=re.S)]
    data = {}
    if headers == ["", "metric", "value"] or headers == ["metric", "value"]:
        for r in rows[1:]:
            cols = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, flags=re.S)]
            if len(cols) >= 3:
                data[cols[-2]] = cols[-1]
    else:
        vals = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", rows[1], flags=re.S)]
        for k, v in zip(headers, vals):
            if k:
                data[k] = v
    return data


def extract_notebook_resources() -> dict:
    res = {}
    for fname in NB_ORDER:
        nb = nbformat.read(NB_DIR / fname, as_version=4)
        merged = {}
        stream_all = []
        test_payloads = []
        val_payloads = []
        for cell in nb.cells:
            for out in cell.get("outputs", []):
                if out.get("output_type") == "stream":
                    stream_all.append(out.get("text", ""))
                data = out.get("data", {})
                if "text/html" in data:
                    kv = parse_html_kv_or_wide(data["text/html"])
                    for k, v in kv.items():
                        merged.setdefault(k, v)
                        merged[k] = v
                if "text/plain" in data and "CEBC Official Test" in data["text/plain"]:
                    for ln in data["text/plain"].splitlines():
                        parts = ln.split()
                        if len(parts) == 2:
                            merged[parts[0]] = parts[1]
                pl = data.get("application/json")
                if isinstance(pl, dict) and "metadata" in pl and "records" in pl:
                    sp = str(pl["metadata"].get("split", "")).lower()
                    origin = out.get("metadata", {}).get("rnml_origin", "current")
                    if sp == "test":
                        test_payloads.append(pl)
                    elif sp == "validation":
                        if not fname.startswith(("11_", "12_")) or origin == "reproduced":
                            val_payloads.append(pl)

        txt = "\n".join(stream_all)
        m_par = re.search(r"Trainable parameters:\s*([\d,]+)\s*/\s*([\d,]+)", txt)
        if m_par and "trainable_parameters" not in merged:
            merged["trainable_parameters"] = m_par.group(1).replace(",", "")
            merged["total_parameters"] = m_par.group(2).replace(",", "")
        m_cebc = re.search(r"Total train seconds:\s*([\d.]+)", txt)
        if m_cebc and "train_seconds" not in merged:
            merged["train_seconds"] = m_cebc.group(1)
        m_cebc_mem = re.search(r"Train peak allocated MiB:\s*([\d.]+)", txt)
        if m_cebc_mem and "train_peak_allocated_mib" not in merged:
            merged["train_peak_allocated_mib"] = m_cebc_mem.group(1)
        m_cebc_p = re.search(r"Trainable parameters:\s*([\d,]+)", txt)
        if m_cebc_p and "trainable_parameters" not in merged:
            merged["trainable_parameters"] = m_cebc_p.group(1).replace(",", "")

        if fname.startswith(("09_", "10_")):
            for cell in nb.cells:
                s_txt = "\n".join(o.get("text", "") for o in cell.get("outputs", []) if o.get("output_type") == "stream")
                if "peak" in s_txt.lower() or "train" in s_txt.lower():
                    for pat, key in [
                        (r"train(?:ing)?[_ ]seconds[:=]\s*([\d.]+)", "train_seconds"),
                        (r"elapsed_seconds[\"']?\s*[:=]\s*([\d.]+)", "train_seconds"),
                        (r"Trainable parameters:\s*([\d,]+)\s*/\s*([\d,]+)", "pair_params"),
                    ]:
                        mm = re.search(pat, s_txt, flags=re.I)
                        if mm:
                            if key == "pair_params":
                                merged["trainable_parameters"] = mm.group(1).replace(",", "")
                                merged["total_parameters"] = mm.group(2).replace(",", "")
                            else:
                                merged.setdefault(key, mm.group(1))
                for o in cell.get("outputs", []):
                    tp = o.get("data", {}).get("text/plain", "")
                    if "train_seconds" in tp and "elapsed" not in tp:
                        for ln in tp.splitlines():
                            for tok in ("train_seconds", "train_peak_allocated_mib", "prediction_seconds", "prediction_peak_allocated_mib", "trainable_parameters", "total_parameters", "test_prediction_seconds", "test_prediction_peak_allocated_mib"):
                                if ln.strip().startswith(tok):
                                    merged[tok] = ln.split()[-1]

        res[fname] = {
            "scalars": merged,
            "val_payloads": val_payloads,
            "test_payloads": test_payloads,
        }

    exec_log = json.loads((P2_DIR / "t0_1_execution_log.json").read_text(encoding="utf-8"))
    for fname in NB_ORDER:
        if fname in exec_log and "elapsed_seconds" in exec_log[fname]:
            res[fname]["scalars"]["notebook_wall_seconds"] = str(exec_log[fname]["elapsed_seconds"])

    summary_clean = {
        fname: {
            "scalars": info["scalars"],
            "test_meta": [p["metadata"] for p in info["test_payloads"]],
            "val_meta": [p["metadata"] for p in info["val_payloads"]],
        }
        for fname, info in res.items()
    }
    (P2_DIR / "notebook_resource_table.json").write_text(json.dumps(summary_clean, indent=2), encoding="utf-8")
    return res


# Reversible unique alias table (no ambiguous truncation)
INTENT_ALIASES = {
    "balance_not_updated_after_bank_transfer": "bal_not_upd_bank_xfer",
    "balance_not_updated_after_cheque_or_cash_deposit": "bal_not_upd_cash_dep",
    "direct_debit_payment_not_recognised": "direct_debit_not_recog",
    "transfer_not_received_by_recipient": "xfer_not_recv_recip",
    "card_payment_not_recognised": "card_pmt_not_recog",
    "card_payment_fee_charged": "card_pmt_fee_chg",
    "supported_cards_and_currencies": "supp_cards_curr",
    "get_disposable_virtual_card": "get_disp_virt_card",
    "disposable_card_limits": "disp_card_limits",
    "virtual_card_not_working": "virt_card_not_wrk",
    "getting_virtual_card": "get_virt_card",
    "unable_to_verify_identity": "unable_verify_id",
    "verify_my_identity": "verify_my_id",
    "why_verify_identity": "why_verify_id",
    "card_delivery_estimate": "card_deliv_est",
    "beneficiary_not_allowed": "benefic_not_allow",
    "declined_card_payment": "declined_card_pmt",
    "reverted_card_payment?": "reverted_card_pmt?",
    "transfer_fee_charged": "xfer_fee_chg",
    "transfer_into_account": "xfer_into_acct",
    "fiat_currency_support": "fiat_curr_support",
    "ingredient_substitution": "ingredient_subst",
    "shopping_list_update": "shopping_list_upd",
    "restaurant_suggestion": "restaurant_sugg",
    "restaurant_reservation": "restaurant_res",
    "schedule_maintenance": "schedule_maint",
    "lost_or_stolen_card": "lost_stolen_card",
    "who_do_you_work_for": "who_work_for",
}


def shorten_intent(name: str, max_len: int = 48) -> str:
    """Preserve full intent labels whenever possible; only fall back to reversible aliases if exceedingly long."""
    if len(name) <= max_len:
        return name
    out = INTENT_ALIASES.get(name, name)
    if len(out) > max_len:
        out = out[: max_len - 1].rstrip("_") + "…"
    return out


def plot_fig01_pipeline() -> None:
    """Clean, low-density data-flow pipeline separating Training-Only branches from the shared Encoder->Logits->Argmax spine."""
    fig, ax = plt.subplots(figsize=(7.05, 2.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 41.0)
    ax.axis("off")

    # Background zone: Training-Only Branches (does NOT enclose shared Encoder+LoRA or Logits)
    train_zone = patches.FancyBboxPatch(
        (45.5, 1.8), 38.2, 34.0,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.0, linestyle="--", zorder=1,
    )
    ax.add_patch(train_zone)
    ax.text(69.5, 35.2, "Training-Only Branches (Require Gold Labels y)", ha="center", va="top",
            fontsize=8.2, fontweight="bold", color="#334155", zorder=2)

    # Background zone: Inference Path
    infer_zone = patches.FancyBboxPatch(
        (85.5, 12.8), 13.8, 13.4,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor="#EFF6FF", edgecolor=OI_BLUE, linewidth=1.05, linestyle="-", zorder=1,
    )
    ax.add_patch(infer_zone)
    ax.text(92.4, 13.5, "Inference Path\n(Logits Only)", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=OI_BLUE, zorder=2)

    def node(x, y, w, h, title, subtitle="", fc="white", ec=OI_DARK, lw=1.2, tc=None):
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(p)
        t_col = tc if tc else ec
        if subtitle:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color=t_col, zorder=4)
            ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                    fontsize=8.0, color="#334155", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color=t_col, zorder=4)

    def arrow(x1, y1, x2, y2, lbl="", lx=None, ly=None, col="#334155", ls="-", lw=1.2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1), zorder=4,
            arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0),
        )
        if lbl:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(tx, ty, lbl, ha="center", va="center", fontsize=8.0, color=col, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92))

    # Distinct left inputs (outside Training-Only box)
    node(0.8, 25.0, 14.0, 6.2, "Training Pool", "Pool x; gold label y", fc="#F1F5F9", ec=OI_SLATE)
    node(0.8, 12.6, 14.0, 6.2, "Test Input", "Utterance x only", fc="#EFF6FF", ec=OI_BLUE, lw=1.3)

    # Shared computation spine (outside Training-Only box)
    node(18.2, 18.6, 14.2, 6.6, "Encoder + LoRA", "& Head (shared)", fc="white", ec=OI_DARK, lw=1.35)
    node(35.0, 18.8, 8.8, 6.2, "Logits", "z = f(x)", fc="white", ec=OI_DARK, lw=1.25)

    # Training-Only components inside dashed zone
    node(47.2, 26.8, 15.2, 5.2, "OOF Task Graph", "Pool confusions", fc="#E0F2FE", ec=OI_BLUE)
    node(64.8, 26.8, 13.8, 5.2, "Ranked Margin", "Graph + mask + y", fc="#FFF7ED", ec=OI_ORANGE)
    node(55.5, 17.6, 13.2, 4.6, "CE Loss", "Logits vs. gold y", fc="#F1F5F9", ec=OI_SLATE)
    node(47.2, 7.6, 11.4, 5.0, "Hidden", "Mean-pool", fc="white", ec=OI_SLATE)
    node(61.5, 7.6, 14.0, 5.0, "EMA Prototype", "Gate(z,y) + cos", fc="#F5F3FF", ec=OI_PURPLE)
    node(77.4, 16.5, 5.2, 6.8, "Joint\nLoss", "", fc="#EEF2FF", ec=OI_DARK)

    # Inference Argmax inside Inference Path zone
    node(87.0, 19.6, 10.8, 5.4, "Argmax", "Pred. intent", fc="white", ec=OI_BLUE, lw=1.3)

    # Input x -> Shared Encoder + LoRA + Head
    arrow(15.1, 27.0, 18.0, 23.0, "", col=OI_SLATE)
    arrow(15.1, 15.7, 18.0, 20.4, "", col=OI_BLUE, lw=1.3)

    # Gold label y & Pool -> OOF Task Graph (routed cleanly along top above shared spine)
    ax.plot([7.8, 7.8, 47.0], [31.5, 38.2, 38.2], color=OI_BLUE, lw=1.15, ls="--", zorder=3)
    arrow(47.0, 38.2, 54.8, 32.3, "Pool (x, y)", lx=27.5, ly=38.2, col=OI_BLUE, ls="--", lw=1.15)

    # Shared spine: Encoder -> Logits -> (Test path routed cleanly above Training-Only box)
    arrow(32.7, 21.9, 34.7, 21.9, "", col=OI_DARK, lw=1.35)
    ax.plot([39.4, 39.4, 92.4, 92.4], [25.3, 39.6, 39.6, 25.3], color=OI_BLUE, lw=1.35, ls="-", zorder=3)
    arrow(92.4, 27.0, 92.4, 25.3, "", col=OI_BLUE, lw=1.35)
    ax.text(67.0, 39.6, "Test inference: shared Encoder + Head -> Logits -> Argmax", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=OI_BLUE, zorder=5,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none"))

    # Logits -> Training losses (including Confidence Gate to EMA Prototype)
    arrow(44.1, 23.0, 64.5, 29.0, "", col=OI_ORANGE)
    arrow(44.1, 21.5, 55.2, 19.9, "", col=OI_SLATE)
    arrow(44.1, 19.5, 64.0, 12.9, "", col=OI_PURPLE, ls="--", lw=1.05)
    # Encoder -> Hidden -> EMA Prototype
    ax.plot([25.3, 25.3, 46.9], [18.3, 10.1, 10.1], color=OI_PURPLE, lw=1.15, ls="-", zorder=3)
    arrow(45.5, 10.1, 46.9, 10.1, "", col=OI_PURPLE, lw=1.15)
    arrow(58.9, 10.1, 61.2, 10.1, "", col=OI_PURPLE, lw=1.15)
    # OOF Graph -> Ranked Margin
    arrow(62.7, 29.4, 64.5, 29.4, "", col=OI_BLUE, ls="--")

    # Losses -> Joint Loss
    arrow(78.9, 28.8, 79.8, 23.6, "", col=OI_ORANGE)
    arrow(69.0, 19.9, 77.1, 19.9, "", col=OI_SLATE)
    arrow(75.8, 10.1, 79.8, 16.2, "", col=OI_PURPLE)

    # Gradient update loop back to Encoder + LoRA
    ax.plot([80.0, 80.0, 22.0, 22.0], [16.2, 4.0, 4.0, 18.3], color=OI_DARK, lw=1.15, ls=":", zorder=3)
    arrow(22.0, 16.8, 22.0, 18.3, "", col=OI_DARK, lw=1.15)
    ax.text(53.0, 4.0, "Gradient update (training only)", ha="center", va="center",
            fontsize=8.1, color=OI_DARK, zorder=5,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#F8FAFC", edgecolor="none"))

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(FIG_DIR / "fig01_rnml_pipeline.pdf", format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_fig02_ablation() -> None:
    t11 = json.loads((P1_DIR / "t1_1_results.json").read_text(encoding="utf-8"))["runs"]
    truth = json.loads((P2_DIR / "Phase2_Single_Source_of_Truth.json").read_text(encoding="utf-8"))
    t02 = json.loads((P2_DIR / "t0_2_t2_results.json").read_text(encoding="utf-8"))["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.95), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel (a): Separate Val (Few-Shot) vs Held-Out Official Test (Full-Pool)
    regimes = [
        ("B77\n5-sh", "banking77", 5),
        ("B77\n10-sh", "banking77", 10),
        ("C150\n5-sh", "clinc150", 5),
        ("C150\n10-sh", "clinc150", 10),
        ("B77\nFull", "banking77", "full"),
        ("C150\nFull", "clinc150", "full"),
    ]
    methods = [
        ("pissa", "PiSSA", OI_PURPLE, "//"),
        ("rnml_v1", "RNML-L", OI_SKY, ""),
        ("rnml_v2", "RNML", OI_BLUE, ""),
        ("fastfit", "FastFit", OI_ORANGE, ".."),
    ]
    x = np.arange(len(regimes))
    width = 0.195
    ot = truth["official_test"]

    # Shaded Dev zone vs Held-out Test zone
    ax1.axvspan(-0.52, 3.5, facecolor="#F1F5F9", alpha=0.85, zorder=0)
    ax1.axvline(3.5, color="#475569", linewidth=1.0, linestyle=":", zorder=2)
    ax1.text(1.5, 11.1, "Dev: Few-Shot Val (FP32)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#334155")
    ax1.text(4.5, 11.1, "Official Test\n(Full Pool)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#334155")

    for mi, (mkey, mlabel, color, hatch) in enumerate(methods):
        vals = []
        for _, ds, shot in regimes:
            if shot == "full":
                ref_acc = np.mean([100 * ot[ds]["standard_lora"][str(s)]["accuracy"] for s in (42, 123, 456)])
                if mkey == "fastfit":
                    ref42 = 100 * ot[ds]["standard_lora"]["42"]["accuracy"]
                    cand42 = 100 * ot[ds]["fastfit"]["42"]["accuracy"]
                    vals.append(cand42 - ref42)
                elif mkey == "pissa":
                    cand_acc = np.mean([100 * ot[ds]["pissa_fp16"][str(s)]["accuracy"] for s in (42, 123, 456)])
                    vals.append(cand_acc - ref_acc)
                else:
                    cand_acc = np.mean([100 * ot[ds][mkey][str(s)]["accuracy"] for s in (42, 123, 456)])
                    vals.append(cand_acc - ref_acc)
            else:
                ref = np.mean([100 * t11[f"{ds}|{shot}|lora|{s}"]["accuracy"] for s in (42, 123, 456)])
                cand = np.mean([100 * t11[f"{ds}|{shot}|{mkey}|{s}"]["accuracy"] for s in (42, 123, 456)])
                vals.append(cand - ref)
        offset = (mi - 1.5) * width
        bars = ax1.bar(
            x + offset, vals, width=width * 0.92, label=mlabel, color=color,
            hatch=hatch, alpha=0.92, edgecolor=OI_DARK, linewidth=0.45, zorder=3,
        )
        for bi, b in enumerate(bars):
            v = vals[bi]
            bx = b.get_x() + b.get_width() / 2
            if mkey == "rnml_v2" and bi in (2, 3):
                ax1.annotate(
                    f"{v:+.2f}", xy=(bx, v + 0.08), xytext=(bx - 0.34, v + 2.25),
                    ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=OI_BLUE,
                    arrowprops=dict(arrowstyle="-", color=OI_BLUE, lw=0.8, shrinkA=1, shrinkB=1),
                )
            elif mkey == "rnml_v2" and bi == 4:
                ax1.text(bx, v + 0.25, f"{v:+.2f}", ha="center", va="bottom",
                         fontsize=7.9, fontweight="bold", color=OI_BLUE)

    ax1.axhline(0, color="#334155", linewidth=0.85, linestyle="--", zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in regimes])
    ax1.set_ylabel(r"$\Delta$ Accuracy vs LoRA (pp)")
    ax1.set_title("(a) Regime Boundary: Dev vs Official Test", pad=6)
    ax1.set_xlim(-0.52, 5.52)
    ax1.set_ylim(-2.9, 11.6)
    ax1.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.06, 0.90),
               handlelength=1.2, columnspacing=0.8, borderpad=0.2)

    # Panel (b): Seed-42 FP16 Test Anisotropy vs Calibration ECE
    m_styles = [
        ("full_ft", "Full-FT", "D", OI_DARK),
        ("pissa", "PiSSA", "s", OI_PURPLE),
        ("standard_lora", "LoRA", "o", OI_SLATE),
        ("rnml_v1", "RNML-L", "^", OI_SKY),
        ("rnml_v2", "RNML", "*", OI_BLUE),
    ]
    pts = {}
    for ds, fill in (("banking77", False), ("clinc150", True)):
        for mk, ml, marker, col in m_styles:
            r = t02[f"{ds}|{mk}|42"]
            aniso = r["t2_geometry"]["cls"]["mean_pairwise_cos_anisotropy"]
            ece = r["t2_calibration_test"]["ece_15bin"]
            pts[(ds, mk)] = (aniso, ece)
            ms = 82 if marker == "*" else 40
            ax2.scatter(
                aniso, ece, marker=marker, s=ms,
                facecolor=col if fill else "white", edgecolor=col, linewidth=1.2,
                label=ml if ds == "clinc150" else None,
                zorder=5 if mk == "rnml_v2" else 3,
            )

    ax2.annotate("B77 Full-FT\n(ECE 0.158)", xy=pts[("banking77", "full_ft")], xytext=(0.036, 0.140),
                 fontsize=7.9, color=OI_DARK, arrowprops=dict(arrowstyle="-", color=OI_SLATE, lw=0.7))
    ax2.annotate("C150 Full-FT\n(0.060)", xy=pts[("clinc150", "full_ft")], xytext=(0.022, 0.088),
                 fontsize=7.9, color=OI_DARK, arrowprops=dict(arrowstyle="-", color=OI_SLATE, lw=0.7))
    ax2.annotate("B77 LoRA\n(0.051)", xy=pts[("banking77", "standard_lora")], xytext=(0.088, 0.036),
                 fontsize=7.9, color=OI_SLATE, arrowprops=dict(arrowstyle="-", color=OI_SLATE, lw=0.7))
    ax2.annotate("B77 RNML\n(0.059)", xy=pts[("banking77", "rnml_v2")], xytext=(0.105, 0.082),
                 fontsize=7.9, fontweight="bold", color=OI_BLUE,
                 arrowprops=dict(arrowstyle="-", color=OI_BLUE, lw=0.75))
    ax2.annotate("C150 PEFT\n(0.017–0.020)", xy=pts[("clinc150", "rnml_v2")], xytext=(0.034, 0.008),
                 fontsize=7.9, fontweight="bold", color=OI_BLUE,
                 arrowprops=dict(arrowstyle="-", color=OI_BLUE, lw=0.75))

    ax2.text(0.98, 0.97, "Open: B77 | Filled: C150", transform=ax2.transAxes,
             ha="right", va="top", fontsize=7.9, color="#334155",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6))
    ax2.set_xlabel("CLS Mean Pairwise Cosine Anisotropy")
    ax2.set_ylabel("Official Test ECE (15-bin)")
    ax2.set_title("(b) Anisotropy vs ECE (Seed 42, FP16)", pad=6)
    ax2.set_xlim(-0.015, 0.265)
    ax2.set_ylim(-0.004, 0.178)
    ax2.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.85), handletextpad=0.35, fontsize=7.9)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig02_ablation.pdf", format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_fig03_confusion() -> None:
    audit = json.loads((P1_DIR / "manual_error_audit.json").read_text(encoding="utf-8"))
    items = audit["items"] if isinstance(audit, dict) else audit
    shared = [r for r in items if r["sample_group"] == "shared_error_5methods"]

    nb11 = nbformat.read(NB_DIR / "11_RNML_banking77.ipynb", as_version=4)
    nb12 = nbformat.read(NB_DIR / "12_RNML_clinc150.ipynb", as_version=4)

    def extract_seed_test_preds(nb):
        out = {}
        for cell in nb.cells:
            for o in cell.get("outputs", []):
                pl = o.get("data", {}).get("application/json")
                if isinstance(pl, dict) and str(pl.get("metadata", {}).get("split", "")).lower() == "test":
                    cfg = pl["metadata"]["configuration"]
                    v, s = cfg["variant"], int(cfg["train_seed"])
                    if v in ("standard_lora", "rnml_v1", "rnml_v2"):
                        recs = pl["records"]
                        out[(v, s)] = (
                            np.array([int(r["true_class_id"]) for r in recs]),
                            np.array([int(r["predicted_class_id"]) for r in recs]),
                        )
        return out

    p11 = extract_seed_test_preds(nb11)
    p12 = extract_seed_test_preds(nb12)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.60), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel (a): 4-Category Audit of 86 shared errors (Okabe-Ito Blue vs Orange + Hatch)
    cats = [
        ("Fine-grained Discrimination Error", "Fine\nDiscrim."),
        ("Semantic Ambiguity", "Semantic\nAmbiguity"),
        ("Suspected Annotation Error", "Suspected\nLabel Err."),
        ("Other or Uncertain", "Other /\nUncertain"),
    ]
    b_cnt = Counter(r["error_category"] for r in shared if r["dataset"] == "BANKING77")
    c_cnt = Counter(r["error_category"] for r in shared if r["dataset"] == "CLINC150")
    x = np.arange(len(cats))
    b_vals = [100.0 * b_cnt[k] / 46.0 for k, _ in cats]
    c_vals = [100.0 * c_cnt[k] / 40.0 for k, _ in cats]

    w = 0.36
    b1 = ax1.bar(x - w / 2, b_vals, width=w, label="B77 (n=46)", color=OI_BLUE, edgecolor=OI_DARK, linewidth=0.45)
    b2 = ax1.bar(x + w / 2, c_vals, width=w, label="C150 (n=40)", color=OI_ORANGE, hatch="//", edgecolor=OI_DARK, linewidth=0.45)
    for bar, cnt_raw in zip(b1, [b_cnt[k] for k, _ in cats]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{cnt_raw}", ha="center", va="bottom", fontsize=8.0)
    for bar, cnt_raw in zip(b2, [c_cnt[k] for k, _ in cats]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{cnt_raw}", ha="center", va="bottom", fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cats])
    ax1.set_ylabel("Share of Shared Errors (%)")
    ax1.set_title("(a) Audit of 86 Five-Method Shared Val Errors", pad=6)
    ax1.set_ylim(0, 56)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.0)

    # Panel (b): Descriptive 3-seed discordant counts (Blue vs Orange+Hatch, no red/green)
    groups = [
        ("B77\nRNML-L", p11, "rnml_v1"),
        ("B77\nRNML", p11, "rnml_v2"),
        ("C150\nRNML-L", p12, "rnml_v1"),
        ("C150\nRNML", p12, "rnml_v2"),
    ]
    corr_totals, reg_totals = [], []
    for _, pmap, var in groups:
        tc, tg = 0, 0
        for s in (42, 123, 456):
            y, lp = pmap[("standard_lora", s)]
            _, cp = pmap[(var, s)]
            tc += int(((lp != y) & (cp == y)).sum())
            tg += int(((lp == y) & (cp != y)).sum())
        corr_totals.append(tc)
        reg_totals.append(tg)

    xg = np.arange(len(groups))
    g1 = ax2.bar(xg - 0.18, corr_totals, width=0.34, label="Corrections vs LoRA", color=OI_BLUE, edgecolor=OI_DARK, linewidth=0.45)
    g2 = ax2.bar(xg + 0.18, reg_totals, width=0.34, label="Regressions vs LoRA", color=OI_ORANGE, hatch="//", edgecolor=OI_DARK, linewidth=0.45)
    for idx_g, (bc, br) in enumerate(zip(g1, g2)):
        ax2.text(bc.get_x() + bc.get_width() / 2, bc.get_height() + 1.2, str(corr_totals[idx_g]),
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=OI_BLUE)
        ax2.text(br.get_x() + br.get_width() / 2, br.get_height() + 1.2, str(reg_totals[idx_g]),
                 ha="center", va="bottom", fontsize=8.0, color=OI_ORANGE)
        net = corr_totals[idx_g] - reg_totals[idx_g]
        ax2.text(xg[idx_g], max(corr_totals[idx_g], reg_totals[idx_g]) + 7.2, f"net {net:+d}",
                 ha="center", va="bottom", fontsize=8.0, color=OI_DARK)

    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("3-Seed Descriptive Flip Count")
    ax2.set_title("(b) Descriptive Official Test Flip Balance", pad=6)
    ax2.set_ylim(0, 84)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.0)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig03_confusion.pdf", format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_appendix_figures(nb_res: dict) -> None:
    """Vertical 2x1 layout for Appendices A-L targeting ~10 pt rendered fonts and full intent labels."""
    method_disp = {"rnml_v2": "RNML", "rnml_v1": "RNML-L"}
    for idx, fname in enumerate(NB_ORDER, start=1):
        out_path = FIG_DIR / f"app{idx:02d}.pdf"
        info = nb_res[fname]
        t_payloads = info["test_payloads"]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.00, 5.10), gridspec_kw={"height_ratios": [1.05, 1.0]})

        if fname.startswith(("11_", "12_")):
            by_var = {}
            s42_v2 = None
            for pl in t_payloads:
                cfg = pl["metadata"]["configuration"]
                var = cfg["variant"]
                by_var.setdefault(var, []).append(100.0 * pl["metadata"]["accuracy"])
                if var == "rnml_v2" and int(cfg["train_seed"]) == 42:
                    s42_v2 = pl["records"]
            short = {
                "standard_lora": "LoRA (ref)",
                "standard_margin_control": "Std. Margin",
                "component_ablation": "Fixed-1.0",
                "component_ablation_matched": "Fixed-0.7",
                "random_control": "Random",
                "task_margin_only": "RNML-T",
                "tfidf_prototype": "RNML-L+P",
                "rnml_v1": "RNML-L",
                "rnml_v2": "RNML",
            }
            ordered = sorted(by_var.items(), key=lambda kv: np.mean(kv[1]))
            y_pos = np.arange(len(ordered))
            means = [np.mean(v) for _, v in ordered]
            sds = [np.std(v, ddof=1) for _, v in ordered]
            cols = [
                OI_BLUE if k == "rnml_v2" else (
                    OI_SKY if k == "rnml_v1" else (
                        OI_SLATE if k == "standard_lora" else (
                            OI_ORANGE if k == "standard_margin_control" else "#CBD5E1"
                        )
                    )
                )
                for k, _ in ordered
            ]
            lora_mean = np.mean(by_var["standard_lora"])
            ax1.axvline(lora_mean, color=OI_SLATE, ls="--", lw=1.0, zorder=1, label="LoRA mean")
            ax1.errorbar(
                means, y_pos, xerr=sds, fmt="none", ecolor=OI_DARK, elinewidth=1.25, capsize=3.5, zorder=2,
            )
            ax1.scatter(means, y_pos, s=52, c=cols, edgecolors=OI_DARK, linewidths=0.75, zorder=3)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels([short.get(k, k) for k, _ in ordered], fontsize=9.8)
            ax1.set_ylim(-0.6, len(ordered) - 0.4)
            ax1.tick_params(axis="x", labelsize=9.6)
            xmin = min(m - sd for m, sd in zip(means, sds)) - 0.18
            xmax_bar = max(m + sd for m, sd in zip(means, sds))
            span = max(0.55, xmax_bar - xmin)
            xmax = xmax_bar + span * 0.34
            ax1.set_xlim(xmin, xmax)
            ax1.set_xlabel("Official Test Accuracy (%, Mean ± SD)", fontsize=10.2)
            ax1.set_title("9-Condition 3-Seed Accuracy (Mean ± SD, Not 95% CI)", fontsize=10.6, fontweight="bold", pad=5)
            for yp, m, sd in zip(y_pos, means, sds):
                ax1.text(m + sd + span * 0.03, yp, f"{m:.2f} ± {sd:.2f}%", va="center", ha="left", fontsize=9.5, color=OI_DARK)

            recs = s42_v2
            ds_tag = "RNML (s=42)"
        else:
            pl = t_payloads[0]
            recs = pl["records"]
            true_arr = np.array([int(r["true_class_id"]) for r in recs])
            pred_arr = np.array([int(r["predicted_class_id"]) for r in recs])
            id2name = {int(r["true_class_id"]): r["true_intent"] for r in recs}
            cids = sorted(id2name)
            _, _, f1s, _ = precision_recall_fscore_support(true_arr, pred_arr, labels=cids, zero_division=0)
            pairs_f1 = sorted(zip(f1s, [shorten_intent(id2name[c], 48) for c in cids]))[:10]
            y_pos = np.arange(len(pairs_f1))
            ax1.barh(y_pos, [100 * f for f, _ in pairs_f1], color=OI_BLUE, edgecolor=OI_DARK, linewidth=0.5, height=0.68)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels([n for _, n in pairs_f1], fontsize=9.6)
            ax1.tick_params(axis="x", labelsize=9.6)
            ax1.set_xlim(0, 112)
            ax1.set_xlabel("Per-Class Test F1 (%)", fontsize=10.2)
            ax1.set_title("Lowest-10 Per-Class Official Test F1", fontsize=11.0, fontweight="bold", pad=5)
            for yp, (f, _) in zip(y_pos, pairs_f1):
                ax1.text(100 * f + 1.5, yp, f"{100*f:.1f}%", va="center", ha="left", fontsize=9.6)
            mname = pl["metadata"]["method"]
            ds_tag = f"{method_disp.get(mname, mname)} (s=42)"

        err_cnt = Counter((shorten_intent(r["true_intent"], 48), shorten_intent(r["predicted_intent"], 48)) for r in recs if not r["correct"])
        top8 = err_cnt.most_common(8)[::-1]
        yc = np.arange(len(top8))
        ax2.barh(yc, [c for _, c in top8], color=OI_ORANGE, edgecolor=OI_DARK, linewidth=0.5, height=0.65)
        ax2.set_yticks(yc)
        lbls = [f"{a} -> {b}" if len(a) + len(b) <= 44 else f"{a}\n-> {b}" for (a, b), _ in top8]
        ax2.set_yticklabels(lbls, fontsize=9.5, linespacing=0.95)
        ax2.tick_params(axis="x", labelsize=9.6)
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.set_xlabel("Test Error Count", fontsize=10.2)
        ax2.set_title(f"Top-8 Official Test Confusions ({ds_tag})", fontsize=11.0, fontweight="bold", pad=5)
        xmax2 = max([c for _, c in top8], default=1) * 1.18
        ax2.set_xlim(0, xmax2)
        for yp, (_, c) in zip(yc, top8):
            ax2.text(c + xmax2 * 0.02, yp, str(c), va="center", ha="left", fontsize=9.6)

        fig.tight_layout(h_pad=1.35)
        fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def main():
    nb_res = extract_notebook_resources()
    plot_fig01_pipeline()
    plot_fig02_ablation()
    plot_fig03_confusion()
    plot_appendix_figures(nb_res)
    pdfs = sorted(FIG_DIR.glob("*.pdf"))
    print(f"GENERATED {len(pdfs)} vector PDF figures in {FIG_DIR}", flush=True)
    for p in pdfs:
        print(f"  {p.name}: {p.stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    main()
