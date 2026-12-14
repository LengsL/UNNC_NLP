"""Phase 5 Reviewer-Grade Audit: LaTeX build, BibTeX rendering, Table III closure, Appendix factual traceability, UK English & isolated ZIP check."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path
import nbformat


ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "CW" / "COMP4153_CW1" / "notebooks"
TEX_DIR = ROOT / "CW" / "RNML_IEEE_Outline" / "RNML_IEEE_Outline"
P2_DIR = Path(__file__).resolve().parent

RENAMED_MAP = [
    ("01_SetFit_banking77.ipynb", "StudentName_12345678_SetFit_banking77.ipynb"),
    ("02_SetFit_clinc150.ipynb", "StudentName_12345678_SetFit_clinc150.ipynb"),
    ("03_FastFit_banking77.ipynb", "StudentName_12345678_FastFit_banking77.ipynb"),
    ("04_FastFit_clinc150.ipynb", "StudentName_12345678_FastFit_clinc150.ipynb"),
    ("05_LoRA_banking77.ipynb", "StudentName_12345678_LoRA_banking77.ipynb"),
    ("06_LoRA_clinc150.ipynb", "StudentName_12345678_LoRA_clinc150.ipynb"),
    ("07_PiSSA_banking77.ipynb", "StudentName_12345678_PiSSA_banking77.ipynb"),
    ("08_PiSSA_clinc150.ipynb", "StudentName_12345678_PiSSA_clinc150.ipynb"),
    ("09_CEBC_banking77.ipynb", "StudentName_12345678_CEBC_banking77.ipynb"),
    ("10_CEBC_clinc150.ipynb", "StudentName_12345678_CEBC_clinc150.ipynb"),
    ("11_RNML_banking77.ipynb", "StudentName_12345678_RNML_banking77.ipynb"),
    ("12_RNML_clinc150.ipynb", "StudentName_12345678_RNML_clinc150.ipynb"),
]


def audit_latex_text() -> None:
    tex = (TEX_DIR / "main.tex").read_text(encoding="utf-8")
    cleaned = re.sub(r"%.*", "", tex)
    cleaned = re.sub(r"\\(?:texttt|cite|label|ref|includegraphics|url|bibliographystyle|bibliography|emph)\{[^}]*\}", " ", cleaned)
    for pat, label in [(r"\\todo\b", r"\todo")]:
        hits = re.findall(pat, tex, flags=re.I)
        assert not hits, f"Forbidden token '{label}' found in main.tex: {hits}"
    for pat, label in [
        (r"\bTODO\b", "TODO"),
        (r"\bTBD\b", "TBD"),
        (r"\bpending\b", "pending"),
        (r"notebooks?\s*14", "notebook 14"),
        (r"notebooks?\s*15", "notebook 15"),
        (r"Amber\s+rules", "Amber rules"),
    ]:
        hits = re.findall(pat, cleaned, flags=re.I)
        assert not hits, f"Forbidden token '{label}' found in main.tex: {hits}"

    us_words = r"\b(neighbors?|regularization|initialization|tokenization|normalization|optimizer|analyze[sd]?|summarize[sd]?|generalization|labeled|behavior|modeling)\b"
    us_hits = re.findall(us_words, cleaned, flags=re.I)
    assert not us_hits, f"US English spellings detected outside code/verbatim: {us_hits}"
    assert "Google Antigravity" in tex and "OpenAI Codex" in tex, "Named AI tools missing from AI Usage Declaration"
    print("[PASS] main.tex: 0 forbidden tokens, 0 US prose spellings, AI tools explicitly named.", flush=True)


def audit_latex_build_and_bib() -> None:
    log_path = TEX_DIR / "main.log"
    aux_path = TEX_DIR / "main.aux"
    bbl_path = TEX_DIR / "main.bbl"
    assert log_path.exists() and aux_path.exists() and bbl_path.exists(), "Compile main.tex + bibtex first"

    log = log_path.read_text(encoding="utf-8", errors="ignore")
    assert "Undefined control sequence" not in log, "Undefined control sequence in main.log"
    assert "There were undefined references" not in log, "Undefined references in main.log"
    assert "Warning: Citation" not in log and "LaTeX Warning: Citation" not in log, "Undefined citation warning"
    overfull = [ln for ln in log.splitlines() if "Overfull \\hbox" in ln]
    assert not overfull, f"Overfull hbox warnings detected: {overfull[:5]}"

    bbl = bbl_path.read_text(encoding="utf-8", errors="ignore")
    assert "I.~n." not in bbl and "I. n." not in bbl, "Broken Casanueva author initial 'I. n.' in main.bbl"
    assert "I.~Casanueva" in bbl, "Expected 'I.~Casanueva' in main.bbl"

    aux = aux_path.read_text(encoding="utf-8")
    app_pages = []
    for line in aux.splitlines():
        m_sec = re.match(r"\\@writefile\{toc\}\{\\contentsline \{section\}\{(?:\\numberline \{([IVX]+)\}|Appendix(?:\\nobreakspace\s+|\s+)([A-L]):).*\}\{(\d+)\}", line)
        if m_sec and m_sec.group(2):
            app_pages.append(int(m_sec.group(3)))
    m_ai = re.search(r"\\newlabel\{sec:ai_usage\}\{\{[^}]*\}\{(\d+)\}", aux)
    ai_page = int(m_ai.group(1)) if m_ai else None

    log_flat = log.replace("\r", "").replace("\n", "")
    m_pages = re.search(r"Output written on main\.pdf \((\d+) pages", log_flat)
    total_pages = int(m_pages.group(1)) if m_pages else None
    print(f"[PASS] LaTeX+BibTeX clean: total={total_pages}p, AI Decl page={ai_page}, Appendices A-L={app_pages}, 0 Overfull hbox.", flush=True)
    assert ai_page is not None and ai_page <= 8, f"Main body exceeded 8.00 pages (AI page={ai_page})"
    assert len(app_pages) == 12, f"Expected 12 Appendices A-L, got {len(app_pages)}: {app_pages}"
    assert app_pages == list(range(app_pages[0], app_pages[0] + 12)), f"Appendices A-L overflowed 1-page-per-appendix: {app_pages}"
    assert total_pages == app_pages[-1], f"Last Appendix overflowed: last={app_pages[-1]} vs total={total_pages}"


def audit_numbers_and_appendices() -> None:
    tex = (TEX_DIR / "main.tex").read_text(encoding="utf-8")
    truth = json.loads((P2_DIR / "Phase2_Single_Source_of_Truth.json").read_text(encoding="utf-8"))
    app_facts = json.loads((P2_DIR / "appendix_verified_facts.json").read_text(encoding="utf-8"))

    # Verify Table III arithmetic closure on key rows
    ot = truth["official_test"]
    for ds, ref_acc in [("banking77", ot["banking77"]["lora"]["42"]["accuracy"] * 100),
                        ("clinc150", ot["clinc150"]["lora"]["42"]["accuracy"] * 100)]:
        for m in ("cebc", "setfit", "fastfit", "pissa"):
            acc = ot[ds][m]["42"]["accuracy"] * 100
            delta = acc - ref_acc
            assert f"{acc:.2f}" in tex, f"Missing {ds} {m} s42 acc {acc:.2f} in main.tex"
            d_str = f"{delta:+.2f}".replace("+", "+").replace("-", "$-")
            # Check magnitude appears in tex
            assert f"{abs(delta):.2f}" in tex, f"Missing {ds} {m} s42 delta {delta:+.2f} in main.tex"

    # Verify all 12 Appendix verified metrics and top confusion pairs match appendix_verified_facts.json
    assert "87.58\\%" not in tex, "Old wrong PiSSA B77 Val F1 (87.58%) still present in main.tex!"
    assert "card-arrival pairs account for 26 errors" not in tex, "Old wrong FastFit Appendix C claim still present!"

    for fname, info in app_facts.items():
        if info["val_s42"] is not None:
            v_f1 = f"{info['val_s42']['macro_f1_pct']:.2f}\\%"
            t_acc = f"{info['test_s42']['accuracy_pct']:.2f}\\%"
            assert v_f1 in tex, f"Appendix for {fname} missing verified Val F1 {v_f1}"
            assert t_acc in tex, f"Appendix for {fname} missing verified Test Acc {t_acc}"
        top1 = info["top8_confusions"][0]
        t_lbl = top1["true_intent"].replace("_", r"\_")
        p_lbl = top1["predicted_intent"].replace("_", r"\_")
        assert t_lbl in tex and p_lbl in tex, f"Appendix for {fname} missing top-1 confusion {top1}"

    print("[PASS] Numeric closure & 12/12 Appendix factual traceability verified (0 discrepancies).", flush=True)


def audit_renamed_staging() -> None:
    stage = P2_DIR / "_rename_staging_tmp"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        for orig, ren in RENAMED_MAP:
            dst = stage / ren
            shutil.copy2(NB_DIR / orig, dst)
            raw = dst.read_text(encoding="utf-8")
            assert "ChatGPT" not in raw, f"ChatGPT found in {orig}"
            nb = nbformat.reads(raw, as_version=4)
            nbformat.validate(nb)

        zip_path = stage / "StudentName_12345678_source.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for _, ren in RENAMED_MAP:
                zf.write(stage / ren, arcname=ren)
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            assert len(names) == 12 and all(n.endswith(".ipynb") and "/" not in n for n in names)
        zip_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"[PASS] Isolated renamed staging ZIP verified: 12 root .ipynb files, {zip_mb:.2f} MB compressed.", flush=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main():
    audit_latex_text()
    audit_latex_build_and_bib()
    audit_numbers_and_appendices()
    audit_renamed_staging()
    print("ALL PHASE 5 AUDITS PASSED.", flush=True)


if __name__ == "__main__":
    main()
