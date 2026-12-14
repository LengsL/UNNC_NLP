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


def plot_fig01_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 2.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F4F6F9", ec="#2B4C7E", lw=1.1):
        p = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.0",
                                   facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=8.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h / 2 - 1.3, body, ha="center", va="center", fontsize=7.0, color="#1F2933", linespacing=1.25)

    def arrow(x1, y1, x2, y2, lbl="", dy=1.2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.1, shrinkA=0, shrinkB=0))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, lbl, ha="center", va="bottom", fontsize=6.7, color="#374151")

    # Left column: Pool & Graph construction
    box(1.5, 19, 20, 12.5, "1. Frozen Training Pool", "Deduplicated Pool\nB77: 8,996 | C150: 14,995\n(Val & Test strictly unseen)", fc="#EDF2F7", ec="#1E3A8A")
    box(1.5, 2.5, 20, 12.5, "2. Pool OOF Task Graph", "3-Fold LoRA OOF Confusions\nRank by error rate, count, ID\nB77: 329 edges | C150: 390\n(Row mask + empty = -1)", fc="#EBF8FF", ec="#2B6CB0")
    arrow(11.5, 19, 11.5, 15.5)

    # Center: LoRA backbone
    box(26.5, 11, 21.5, 16, "3. RoBERTa-base + LoRA", "Rank r=8, alpha=16 (Q, V)\n+ Dense Classification Head\nTrainable: 0.75% (B77)\n / 0.80% (C150) params", fc="#F7FAFC", ec="#111827", lw=1.3)
    arrow(21.5, 24.5, 26.5, 21.5, "Pool texts")

    # Right-top: Masked Margin Loss
    box(54.5, 19, 24.5, 12.5, "4a. Masked Ranked Margin", "Top-5 schedule (1.0 .. 0.4)\nm_{y,k} = max_k(z_n + d_k) - z_y\nMasked mean via 1/B (empty=0)\nWeight lambda_m = 0.10", fc="#FFF5F5", ec="#9B2C2C")
    arrow(48.0, 22.0, 54.5, 25.0, "logits z")
    arrow(21.5, 8.8, 54.5, 22.0, "", dy=0)

    # Right-bottom: Prototype Attraction
    box(54.5, 2.5, 24.5, 12.5, "4b. EMA Prototype Bank", "last hidden mean pool (L2)\nUpdate after step >= 1 epoch\nif correct & conf >= 0.80\nEMA m=0.95 | lambda_p = 0.01", fc="#F0FFF4", ec="#276749")
    arrow(48.0, 15.0, 54.5, 8.8, "h[-1]")

    # Far right: Joint objective + Zero-overhead inference
    box(83.5, 11, 15.0, 16, "5. Joint Loss\n& Inference", "L = CE + 0.1 L_mar\n    + 0.01 L_proto\n\nInference uses z\nonly (0 extra cost)", fc="#FAF5FF", ec="#553C9A", lw=1.2)
    arrow(79.0, 24.5, 83.5, 20.5)
    arrow(79.0, 8.8, 83.5, 16.5)

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig01_rnml_pipeline.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig02_ablation() -> None:
    t11 = json.loads((P1_DIR / "t1_1_results.json").read_text(encoding="utf-8"))["runs"]
    truth = json.loads((P2_DIR / "Phase2_Single_Source_of_Truth.json").read_text(encoding="utf-8"))
    t02 = json.loads((P2_DIR / "t0_2_t2_results.json").read_text(encoding="utf-8"))["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.55), gridspec_kw={"width_ratios": [1.18, 1.0]})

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
                    # Seed 42 matched comparison
                    ref42 = 100 * ot[ds]["standard_lora"]["42"]["accuracy"]
                    cand42 = 100 * ot[ds]["fastfit"]["42"]["accuracy"]
                    vals.append(cand42 - ref42)
                else:
                    cand_acc = np.mean([100 * ot[ds][mkey][str(s)]["accuracy"] for s in (42, 123, 456)])
                    vals.append(cand_acc - ref_acc)
            else:
                ref = np.mean([100 * t11[f"{ds}|{shot}|lora|{s}"]["accuracy"] for s in (42, 123, 456)])
                cand = np.mean([100 * t11[f"{ds}|{shot}|{mkey}|{s}"]["accuracy"] for s in (42, 123, 456)])
                vals.append(cand - ref)
        offset = (mi - 1.5) * width
        bars = ax1.bar(x + offset, vals, width=width * 0.92, label=mlabel, color=color, alpha=0.88, edgecolor="#111827", linewidth=0.35)
        for bi, b in enumerate(bars):
            v = vals[bi]
            # Annotate significant RNML v2 few-shot gains and Full-Test
            if mkey == "rnml_v2" and bi in (2, 3, 4):
                star = "**" if bi in (3, 4) else ""
                ax1.text(b.get_x() + b.get_width() / 2, v + (0.15 if v >= 0 else -0.55), f"{v:+.2f}{star}",
                         ha="center", va="bottom" if v >= 0 else "top", fontsize=6.2, fontweight="bold", color="#991B1B")

    ax1.axhline(0, color="#374151", linewidth=0.8, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in regimes])
    ax1.set_ylabel(r"$\Delta$ Accuracy vs LoRA (pp)")
    ax1.set_title("(a) Regime Boundary: Few-Shot vs Full-Pool Test", pad=6)
    ax1.set_ylim(-3.2, 10.2)
    ax1.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.2, columnspacing=0.9)

    # Panel (b): Anisotropy vs Calibration ECE (T2-1 & T2-2 Seed 42 Official Test)
    m_styles = [
        ("full_ft", "Full-FT", "D", "#111827"),
        ("pissa", "PiSSA", "s", "#8C564B"),
        ("standard_lora", "LoRA", "o", "#6B7280"),
        ("rnml_v1", "RNML v1", "^", "#1F77B4"),
        ("rnml_v2", "RNML v2", "*", "#D62728"),
    ]
    for ds, ds_lbl, fill in (("banking77", "B77", False), ("clinc150", "C150", True)):
        for mk, ml, marker, col in m_styles:
            r = t02[f"{ds}|{mk}|42"]
            aniso = r["t2_geometry"]["cls"]["mean_pairwise_cos_anisotropy"]
            ece = r["t2_calibration_test"]["ece_15bin"]
            ms = 56 if marker == "*" else 34
            ax2.scatter(
                aniso, ece, marker=marker, s=ms,
                facecolor=col if fill else "white", edgecolor=col, linewidth=1.1,
                label=f"{ds_lbl}: {ml}" if ds == "clinc150" else None,
                zorder=4 if mk == "rnml_v2" else 3,
            )
            # Subtle inline text labels for clean legibility
            if ds == "banking77" and mk in ("full_ft", "standard_lora", "rnml_v2"):
                dx, dy = (0.012, -0.005) if mk == "full_ft" else ((0.010, -0.012) if mk == "standard_lora" else (0.010, 0.004))
                ax2.text(aniso + dx, ece + dy, f"B77 {ml}", fontsize=6.3, color=col)
            if ds == "clinc150" and mk in ("full_ft", "rnml_v2"):
                dx, dy = (0.012, 0.002) if mk == "full_ft" else (-0.075, -0.014)
                ax2.text(aniso + dx, ece + dy, f"C150 {ml}", fontsize=6.3, color=col, fontweight="bold" if mk == "rnml_v2" else "normal")

    ax2.set_xlabel("CLS Mean Pairwise Cosine Anisotropy")
    ax2.set_ylabel("Official Test ECE (15-bin)")
    ax2.set_title("(b) Representation Anisotropy vs Calibration ECE", pad=6)
    ax2.set_xlim(-0.015, 0.275)
    ax2.set_ylim(0.0, 0.175)
    ax2.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62), handletextpad=0.3, fontsize=6.8)

    fig.tight_layout(w_pad=1.6)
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

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.65), gridspec_kw={"width_ratios": [1.05, 1.0]})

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
            ax1.barh(y_pos, means, xerr=sds, color=cols, edgecolor="#111827", linewidth=0.4, capsize=2.5, height=0.65)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels([short.get(k, k) for k, _ in ordered], fontsize=7.0)
            xmin = min(means) - 0.6
            xmax = max(means) + 0.65
            ax1.set_xlim(xmin, xmax)
            ax1.set_xlabel("Official Test Accuracy (%)")
            ax1.set_title("9-Condition 3-Seed Mean ± SD", fontsize=8.3)
            for yp, m in zip(y_pos, means):
                ax1.text(m + 0.05, yp, f"{m:.2f}%", va="center", ha="left", fontsize=6.5)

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
            pairs_f1 = sorted(zip(f1s, [id2name[c][:22] for c in cids]))[:10]
            y_pos = np.arange(len(pairs_f1))
            ax1.barh(y_pos, [100 * f for f, _ in pairs_f1], color="#3182CE", edgecolor="#111827", linewidth=0.4, height=0.68)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels([n for _, n in pairs_f1], fontsize=6.8)
            ax1.set_xlim(0, 105)
            ax1.set_xlabel("Per-Class Test F1 (%)")
            ax1.set_title("Lowest-10 Per-Class Official Test F1", fontsize=8.3)
            for yp, (f, _) in zip(y_pos, pairs_f1):
                ax1.text(100 * f + 1.2, yp, f"{100*f:.1f}%", va="center", ha="left", fontsize=6.5)
            ds_tag = f"{pl['metadata']['method']} (s=42)"

        # Right panel: Top-8 Official Test confusion pairs
        err_cnt = Counter((r["true_intent"][:17], r["predicted_intent"][:17]) for r in recs if not r["correct"])
        top8 = err_cnt.most_common(8)[::-1]
        yc = np.arange(len(top8))
        ax2.barh(yc, [c for _, c in top8], color="#DD6B20", edgecolor="#111827", linewidth=0.4, height=0.65)
        ax2.set_yticks(yc)
        ax2.set_yticklabels([f"{a} -> {b}" for (a, b), _ in top8], fontsize=6.5)
        ax2.set_xlabel("Test Error Count")
        ax2.set_title(f"Top-8 Test Confusions ({ds_tag})", fontsize=8.3)
        xmax2 = max([c for _, c in top8], default=1) * 1.22
        ax2.set_xlim(0, xmax2)
        for yp, (_, c) in zip(yc, top8):
            ax2.text(c + xmax2 * 0.02, yp, str(c), va="center", ha="left", fontsize=6.8)

        fig.tight_layout(w_pad=1.4)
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
