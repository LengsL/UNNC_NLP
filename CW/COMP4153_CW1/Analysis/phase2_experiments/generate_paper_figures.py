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

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def parse_html_kv_or_wide(html_str: str) -> dict:
    # Extract table rows from HTML DataFrame output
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
        for ci, cell in enumerate(nb.cells):
            for out in cell.get("outputs", []):
                if out.get("output_type") == "stream":
                    stream_all.append(out.get("text", ""))
                data = out.get("data", {})
                if "text/html" in data:
                    kv = parse_html_kv_or_wide(data["text/html"])
                    for k, v in kv.items():
                        merged.setdefault(k, v)
                        # Prefer latest value for updated metrics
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

        # Special CEBC fallback from text outputs if stored in summary cell 20/22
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

    # Check if CEBC C22/C20 runtime was captured in t0_1_execution_log.json
    exec_log = json.loads((P2_DIR / "t0_1_execution_log.json").read_text(encoding="utf-8"))
    for fname in NB_ORDER:
        if fname in exec_log and "elapsed_seconds" in exec_log[fname]:
            res[fname]["scalars"]["notebook_wall_seconds"] = str(exec_log[fname]["elapsed_seconds"])

    # Clean serializable resource summary without giant sample records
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


def shorten_intent(name: str, max_len: int = 24) -> str:
    rep = [
        ("balance_not_updated_after_bank_transfer", "bal_not_upd_bank_xfer"),
        ("balance_not_updated_after_cheque_or_cash_deposit", "bal_not_upd_cash_dep"),
        ("direct_debit_payment_not_recognised", "direct_debit_not_recog"),
        ("transfer_not_received_by_recipient", "xfer_not_recv_recip"),
        ("card_payment_not_recognised", "card_pmt_not_recog"),
        ("card_payment_fee_charged", "card_pmt_fee_chg"),
        ("supported_cards_and_currencies", "supp_cards_currencies"),
        ("get_disposable_virtual_card", "get_disp_virt_card"),
        ("disposable_card_limits", "disp_card_limits"),
        ("virtual_card_not_working", "virt_card_not_wrk"),
        ("getting_virtual_card", "get_virt_card"),
        ("unable_to_verify_identity", "unable_verify_id"),
        ("verify_my_identity", "verify_my_id"),
        ("why_verify_identity", "why_verify_id"),
        ("card_delivery_estimate", "card_deliv_est"),
        ("beneficiary_not_allowed", "benefic_not_allow"),
        ("declined_card_payment", "declined_card_pmt"),
        ("reverted_card_payment?", "reverted_card_pmt?"),
        ("transfer_fee_charged", "xfer_fee_charged"),
        ("ingredient_substitution", "ingredient_subst"),
        ("shopping_list_update", "shopping_list_upd"),
        ("restaurant_suggestion", "restaurant_sugg"),
        ("restaurant_reservation", "restaurant_res"),
        ("schedule_maintenance", "schedule_maint"),
        ("fiat_currency_support", "fiat_curr_support"),
        ("lost_or_stolen_card", "lost_stolen_card"),
    ]
    out = name
    for old, new in rep:
        if out == old:
            out = new
            break
    if len(out) > max_len:
        out = out[: max_len - 1].rstrip("_") + "…"
    return out


def plot_fig01_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 2.72))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 39)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F4F6F9", ec="#2B4C7E", lw=1.15):
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.45,rounding_size=1.0",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top",
                fontsize=7.8, fontweight="bold", color=ec, zorder=4)
        ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center",
                fontsize=6.9, color="#1F2933", linespacing=1.28, zorder=4)

    def arrow(x1, y1, x2, y2, lbl="", lx=None, ly=None, col="#374151", ls="-"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1), zorder=2,
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.15, linestyle=ls, shrinkA=0, shrinkB=0),
        )
        if lbl:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(tx, ty, lbl, ha="center", va="center", fontsize=6.6, color=col, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88))

    # Left column: Pool & OOF Task Graph
    box(1.0, 23.0, 20.5, 14.0, "1. Frozen Training Pool",
        "Deduplicated Pool only\nB77: 8,996 | C150: 14,995\n(Val & Test strictly unseen)",
        fc="#EDF2F7", ec="#1E3A8A")
    box(1.0, 3.0, 20.5, 14.5, "2. Pool OOF Task Graph",
        "3-Fold LoRA OOF Confusions\nRank: error rate, count, ID\nB77: 329 edges | C150: 390\n" + r"Unused slot $= -1$, mask $\mathbf{M}$",
        fc="#EBF8FF", ec="#2B6CB0")
    arrow(11.25, 22.5, 11.25, 18.0, "3-fold\nOOF", lx=16.0, ly=20.25, col="#2B6CB0")

    # Center: LoRA backbone
    box(28.5, 13.5, 21.0, 15.5, "3. RoBERTa-base + LoRA",
        "Rank " + r"$r=8, \alpha=16$" + " (Q, V)\n+ Dense Classification Head\nTrainable: 0.75% (B77)\n/ 0.80% (C150) params",
        fc="#F7FAFC", ec="#111827", lw=1.3)
    arrow(22.0, 29.0, 28.0, 24.5, "Pool\ntexts", lx=25.0, ly=28.8)

    # Right-top: Masked Margin Loss
    box(58.0, 23.0, 27.0, 14.0, "4a. Masked Ranked Margin",
        r"Top-5 schedule $\delta=(1.0,\dots,0.4)$" + "\n"
        + r"$m_i = \max(0,\,\max_k(z_{i,G_{y_i,k}}+\delta_k)-z_{i,y_i})$" + "\n"
        + r"Masked mean via $1/B$ (empty $\rightarrow 0$)" + "\n"
        + r"Weight $\lambda_m = 0.10$",
        fc="#FFF5F5", ec="#9B2C2C")
    arrow(50.0, 24.5, 57.5, 29.5, r"logits $\mathbf{z}$", lx=53.5, ly=29.2)

    # Clean orthogonal routed path from Box 2 (Task Graph) under Box 3 to Box 4a (never crosses Box 3)
    ax.plot([22.0, 52.8, 52.8], [7.2, 7.2, 26.2], color="#2B6CB0", lw=1.1, ls="--", zorder=2)
    ax.annotate("", xy=(57.5, 26.2), xytext=(52.8, 26.2), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color="#2B6CB0", lw=1.1, ls="--", shrinkA=0, shrinkB=0))
    ax.text(39.0, 5.1, r"Static Pool graph $(\mathbf{G}_{\mathrm{task}}, \mathbf{M})$",
            ha="center", va="center", fontsize=6.6, color="#2B6CB0", zorder=5)

    # Right-bottom: Prototype Attraction
    box(58.0, 3.0, 27.0, 14.5, "4b. EMA Prototype Bank",
        r"Last hidden masked-mean $\hat{\mathbf{u}}_i$ ($L_2$)" + "\n"
        + r"Active after $t \geq W$ (1 epoch)" + "\n"
        + r"Gate: correct & $\mathrm{conf} \geq 0.80$" + "\n"
        + r"EMA $m=0.95$, weight $\lambda_p = 0.01$",
        fc="#F0FFF4", ec="#276749")
    arrow(50.0, 17.5, 57.5, 11.0, r"$\mathbf{H}_{-1}$", lx=54.6, ly=15.5)

    # Far right: Joint objective + Zero-overhead inference
    box(90.5, 11.0, 16.5, 18.0, "5. Joint Loss\n& Inference",
        r"$\mathcal{L}_{\mathrm{CE}} + 0.10\,\mathcal{L}_{\mathrm{mar}}$" + "\n"
        + r"$+\,0.01\,\mathcal{L}_{\mathrm{proto}}$" + "\n\nTest inference:\n"
        + r"$\arg\max_c z_c$ only" + "\n(0 extra cost)",
        fc="#FAF5FF", ec="#553C9A", lw=1.2)
    arrow(85.5, 29.0, 90.0, 23.0)
    arrow(85.5, 10.5, 90.0, 16.5)

    fig.tight_layout(pad=0.15)
    fig.savefig(FIG_DIR / "fig01_rnml_pipeline.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig02_ablation() -> None:
    t11 = json.loads((P1_DIR / "t1_1_results.json").read_text(encoding="utf-8"))["runs"]
    truth = json.loads((P2_DIR / "Phase2_Single_Source_of_Truth.json").read_text(encoding="utf-8"))
    t02 = json.loads((P2_DIR / "t0_2_t2_results.json").read_text(encoding="utf-8"))["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.72), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Regime Boundary ΔAcc vs matched Standard LoRA
    regimes = [
        ("B77\n5-shot", "banking77", 5),
        ("B77\n10-shot", "banking77", 10),
        ("B77\nFull Test", "banking77", "full"),
        ("C150\n5-shot", "clinc150", 5),
        ("C150\n10-shot", "clinc150", 10),
        ("C150\nFull Test", "clinc150", "full"),
    ]
    methods = [
        ("pissa", "PiSSA", "#8C564B"),
        ("rnml_v1", "RNML v1", "#1F77B4"),
        ("rnml_v2", "RNML v2", "#D62728"),
        ("fastfit", "FastFit", "#2CA02C"),
    ]
    x = np.arange(len(regimes))
    width = 0.19
    ot = truth["official_test"]

    for mi, (mkey, mlabel, color) in enumerate(methods):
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
        bars = ax1.bar(x + offset, vals, width=width * 0.90, label=mlabel, color=color,
                       alpha=0.88, edgecolor="#111827", linewidth=0.35)
        for bi, b in enumerate(bars):
            v = vals[bi]
            bx = b.get_x() + b.get_width() / 2
            if mkey == "rnml_v2" and bi == 2:
                # B77 Full Test: plenty of clear space directly above bar
                ax1.text(bx, v + 0.25, f"{v:+.2f}", ha="center", va="bottom",
                         fontsize=6.5, fontweight="bold", color="#991B1B")
            elif mkey == "rnml_v2" and bi in (3, 4):
                # Offset neatly to the upper-left over PiSSA/RNML v1 bars so it has generous whitespace from FastFit
                ax1.annotate(
                    f"{v:+.2f}**", xy=(bx, v + 0.08), xytext=(bx - 0.34, v + 2.35),
                    ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#991B1B",
                    arrowprops=dict(arrowstyle="-", color="#991B1B", lw=0.75, shrinkA=1, shrinkB=1),
                )

    ax1.axhline(0, color="#374151", linewidth=0.8, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in regimes])
    ax1.set_ylabel(r"$\Delta$ Accuracy vs LoRA (pp)")
    ax1.set_title("(a) Regime Boundary: Few-Shot vs Full-Pool Test", pad=6)
    ax1.set_ylim(-3.0, 10.4)
    ax1.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.1, columnspacing=0.8)

    # Panel (b): Anisotropy vs Calibration ECE (T2-1 & T2-2 Seed 42 Official Test)
    m_styles = [
        ("full_ft", "Full-FT", "D", "#111827"),
        ("pissa", "PiSSA", "s", "#8C564B"),
        ("standard_lora", "LoRA", "o", "#6B7280"),
        ("rnml_v1", "RNML v1", "^", "#1F77B4"),
        ("rnml_v2", "RNML v2", "*", "#D62728"),
    ]
    pts = {}
    for ds, fill in (("banking77", False), ("clinc150", True)):
        for mk, ml, marker, col in m_styles:
            r = t02[f"{ds}|{mk}|42"]
            aniso = r["t2_geometry"]["cls"]["mean_pairwise_cos_anisotropy"]
            ece = r["t2_calibration_test"]["ece_15bin"]
            pts[(ds, mk)] = (aniso, ece)
            ms = 62 if marker == "*" else 34
            ax2.scatter(
                aniso, ece, marker=marker, s=ms,
                facecolor=col if fill else "white", edgecolor=col, linewidth=1.15,
                label=ml if ds == "clinc150" else None,
                zorder=5 if mk == "rnml_v2" else 3,
            )

    # Crisp non-overlapping callouts placed strictly in open whitespace (clear of right-hand legend)
    ax2.annotate("B77 Full-FT\n(ECE 0.158)", xy=pts[("banking77", "full_ft")], xytext=(0.032, 0.146),
                 fontsize=6.3, color="#111827", arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.65))
    ax2.annotate("C150 Full-FT\n(ECE 0.060)", xy=pts[("clinc150", "full_ft")], xytext=(0.022, 0.090),
                 fontsize=6.3, color="#111827", arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.65))
    ax2.annotate("B77 LoRA (0.051)", xy=pts[("banking77", "standard_lora")], xytext=(0.072, 0.040),
                 fontsize=6.2, color="#4B5563", arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.65))
    ax2.annotate("B77 RNML v2\n(0.059)", xy=pts[("banking77", "rnml_v2")], xytext=(0.095, 0.078),
                 fontsize=6.3, fontweight="bold", color="#991B1B",
                 arrowprops=dict(arrowstyle="-", color="#D62728", lw=0.7))
    ax2.annotate("C150 PEFT cluster\n(RNML v2: 0.017)", xy=pts[("clinc150", "rnml_v2")], xytext=(0.032, 0.008),
                 fontsize=6.3, fontweight="bold", color="#991B1B",
                 arrowprops=dict(arrowstyle="-", color="#D62728", lw=0.7))

    ax2.text(0.98, 0.96, "Open: B77  |  Filled: C150", transform=ax2.transAxes,
             ha="right", va="top", fontsize=6.4, color="#374151",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.6))
    ax2.set_xlabel("CLS Mean Pairwise Cosine Anisotropy")
    ax2.set_ylabel("Official Test ECE (15-bin)")
    ax2.set_title("(b) Representation Anisotropy vs Calibration ECE", pad=6)
    ax2.set_xlim(-0.015, 0.275)
    ax2.set_ylim(-0.004, 0.178)
    ax2.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86), handletextpad=0.3, fontsize=6.5)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig02_ablation.pdf", format="pdf", bbox_inches="tight")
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.50), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel (a): T0-3 4-Category Audit of 86 shared errors
    cats = [
        ("Fine-grained Discrimination Error", "Fine-grained\nDiscrim.", "#2B6CB0"),
        ("Semantic Ambiguity", "Semantic\nAmbiguity", "#DD6B20"),
        ("Suspected Annotation Error", "Suspected\nAnnotation Err", "#C53030"),
        ("Other or Uncertain", "Other /\nUncertain", "#718096"),
    ]
    b_cnt = Counter(r["error_category"] for r in shared if r["dataset"] == "BANKING77")
    c_cnt = Counter(r["error_category"] for r in shared if r["dataset"] == "CLINC150")
    x = np.arange(len(cats))
    b_vals = [100.0 * b_cnt[k] / 46.0 for k, _, _ in cats]
    c_vals = [100.0 * c_cnt[k] / 40.0 for k, _, _ in cats]

    w = 0.36
    b1 = ax1.bar(x - w / 2, b_vals, width=w, label="BANKING77 (n=46)", color="#1F77B4", edgecolor="#111827", linewidth=0.4)
    b2 = ax1.bar(x + w / 2, c_vals, width=w, label="CLINC150 (n=40)", color="#D95F02", edgecolor="#111827", linewidth=0.4)
    for bar, cnt_raw in zip(b1, [b_cnt[k] for k, _, _ in cats]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9, f"{cnt_raw}", ha="center", va="bottom", fontsize=7.0)
    for bar, cnt_raw in zip(b2, [c_cnt[k] for k, _, _ in cats]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9, f"{cnt_raw}", ha="center", va="bottom", fontsize=7.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in cats])
    ax1.set_ylabel("Share of Shared Errors (%)")
    ax1.set_title("(a) Manual Audit of 86 Five-Method Shared Errors", pad=6)
    ax1.set_ylim(0, 56)
    ax1.legend(frameon=False, loc="upper right", fontsize=7.3)

    # Panel (b): Official Test paired Corrections vs Regressions (rnml_v1 / rnml_v2 vs standard_lora)
    groups = [("B77\nv1", p11, "rnml_v1"), ("B77\nv2", p11, "rnml_v2"), ("C150\nv1", p12, "rnml_v1"), ("C150\nv2", p12, "rnml_v2")]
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
    g1 = ax2.bar(xg - 0.18, corr_totals, width=0.34, label="Corrections vs LoRA", color="#2F855A", edgecolor="#111827", linewidth=0.4)
    g2 = ax2.bar(xg + 0.18, reg_totals, width=0.34, label="Regressions vs LoRA", color="#C53030", edgecolor="#111827", linewidth=0.4)
    for idx_g, (bc, br) in enumerate(zip(g1, g2)):
        ax2.text(bc.get_x() + bc.get_width() / 2, bc.get_height() + 1.2, str(corr_totals[idx_g]), ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#22543D")
        ax2.text(br.get_x() + br.get_width() / 2, br.get_height() + 1.2, str(reg_totals[idx_g]), ha="center", va="bottom", fontsize=7.2, color="#742A2A")
        net = corr_totals[idx_g] - reg_totals[idx_g]
        ax2.text(xg[idx_g], max(corr_totals[idx_g], reg_totals[idx_g]) + 6.5, f"net {net:+d}", ha="center", va="bottom", fontsize=6.9, color="#1F2933")

    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("3-Seed Paired Discordant Count")
    ax2.set_title("(b) Official Test Flip Balance vs Standard LoRA", pad=6)
    ax2.set_ylim(0, 82)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.3)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig03_confusion.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_appendix_figures(nb_res: dict) -> None:
    for idx, fname in enumerate(NB_ORDER, start=1):
        out_path = FIG_DIR / f"app{idx:02d}.pdf"
        info = nb_res[fname]
        t_payloads = info["test_payloads"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.85), gridspec_kw={"width_ratios": [1.06, 1.0]})

        if fname.startswith(("11_", "12_")):
            # Left panel: 9 factorial Official Test Mean +/- SD across 3 seeds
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
                "standard_margin_control": "Std Margin",
                "fixed_1.0": "Fixed 1.0",
                "component_ablation": "RNML-Fixed",
                "component_ablation_matched": "Fixed-Match",
                "random_control": "Random",
                "task_margin_only": "Task Margin",
                "tfidf_prototype": "TF-IDF+Proto",
                "rnml_v1": "RNML v1",
                "rnml_v2": "RNML v2",
            }
            ordered = sorted(by_var.items(), key=lambda kv: np.mean(kv[1]))
            y_pos = np.arange(len(ordered))
            means = [np.mean(v) for _, v in ordered]
            sds = [np.std(v, ddof=1) for _, v in ordered]
            cols = ["#D62728" if k == "rnml_v2" else ("#1F77B4" if k == "rnml_v1" else ("#4A5568" if k == "standard_lora" else "#A0AEC0")) for k, _ in ordered]
            ax1.barh(y_pos, means, xerr=sds, color=cols, edgecolor="#111827", linewidth=0.4, capsize=2.5, height=0.64,
                     error_kw=dict(ecolor="#1F2933", elinewidth=0.9))
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels([short.get(k, k) for k, _ in ordered], fontsize=7.2)
            xmin = min(m - sd for m, sd in zip(means, sds)) - 0.30
            xmax_bar = max(m + sd for m, sd in zip(means, sds))
            span = max(0.6, xmax_bar - xmin)
            xmax = xmax_bar + span * 0.34
            ax1.set_xlim(xmin, xmax)
            ax1.set_xlabel("Official Test Accuracy (%)")
            ax1.set_title("9-Condition 3-Seed Mean ± SD", fontsize=8.4)
            # Place percentage label strictly to the RIGHT of the error bar cap (zero collision)
            for yp, m, sd in zip(y_pos, means, sds):
                ax1.text(m + sd + span * 0.03, yp, f"{m:.2f}%", va="center", ha="left", fontsize=6.8, color="#111827")

            recs = s42_v2
            ds_tag = "RNML v2 (s=42)"
        else:
            pl = t_payloads[0]
            recs = pl["records"]
            true_arr = np.array([int(r["true_class_id"]) for r in recs])
            pred_arr = np.array([int(r["predicted_class_id"]) for r in recs])
            id2name = {int(r["true_class_id"]): r["true_intent"] for r in recs}
            cids = sorted(id2name)
            _, _, f1s, _ = precision_recall_fscore_support(true_arr, pred_arr, labels=cids, zero_division=0)
            pairs_f1 = sorted(zip(f1s, [shorten_intent(id2name[c], 22) for c in cids]))[:10]
            y_pos = np.arange(len(pairs_f1))
            ax1.barh(y_pos, [100 * f for f, _ in pairs_f1], color="#3182CE", edgecolor="#111827", linewidth=0.4, height=0.68)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels([n for _, n in pairs_f1], fontsize=6.9)
            ax1.set_xlim(0, 108)
            ax1.set_xlabel("Per-Class Test F1 (%)")
            ax1.set_title("Lowest-10 Per-Class Official Test F1", fontsize=8.4)
            for yp, (f, _) in zip(y_pos, pairs_f1):
                ax1.text(100 * f + 1.5, yp, f"{100*f:.1f}%", va="center", ha="left", fontsize=6.7)
            ds_tag = f"{pl['metadata']['method']} (s=42)"

        # Right panel: Top-8 Official Test confusion pairs
        err_cnt = Counter((shorten_intent(r["true_intent"], 18), shorten_intent(r["predicted_intent"], 18)) for r in recs if not r["correct"])
        top8 = err_cnt.most_common(8)[::-1]
        yc = np.arange(len(top8))
        ax2.barh(yc, [c for _, c in top8], color="#DD6B20", edgecolor="#111827", linewidth=0.4, height=0.64)
        ax2.set_yticks(yc)
        ax2.set_yticklabels([f"{a} -> {b}" for (a, b), _ in top8], fontsize=6.6)
        ax2.set_xlabel("Test Error Count")
        ax2.set_title(f"Top-8 Test Confusions ({ds_tag})", fontsize=8.4)
        xmax2 = max([c for _, c in top8], default=1) * 1.24
        ax2.set_xlim(0, xmax2)
        for yp, (_, c) in zip(yc, top8):
            ax2.text(c + xmax2 * 0.025, yp, str(c), va="center", ha="left", fontsize=6.9)

        fig.tight_layout(w_pad=1.6)
        fig.savefig(out_path, format="pdf", bbox_inches="tight")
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
