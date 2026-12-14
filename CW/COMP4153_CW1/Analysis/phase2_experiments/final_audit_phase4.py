"""Step 4: Final Phase 4 Consistency, UK English, Page-Budget & Isolated Staging Audit."""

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
P1_DIR = ROOT / "CW" / "COMP4153_CW1" / "Analysis" / "phase1_experiments"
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
    cleaned = re.sub(r"\\(?:texttt|cite|label|ref|includegraphics|url|bibliographystyle|bibliography)\{[^}]*\}", " ", cleaned)
    raw_forbidden = [
        (r"\\todo\b", r"\todo"),
    ]
    prose_forbidden = [
        (r"\bTODO\b", "TODO"),
        (r"\bTBD\b", "TBD"),
        (r"\bpending\b", "pending"),
        (r"notebooks?\s*14", "notebook 14"),
        (r"notebooks?\s*15", "notebook 15"),
        (r"Amber\s+rules", "Amber rules"),
    ]
    for pat, label in raw_forbidden:
        hits = re.findall(pat, tex, flags=re.I)
        assert not hits, f"Forbidden token '{label}' found in main.tex: {hits}"
    for pat, label in prose_forbidden:
        hits = re.findall(pat, cleaned, flags=re.I)
        assert not hits, f"Forbidden token '{label}' found in main.tex: {hits}"

    # Strip remaining formatting before UK/US spelling check
    us_words = r"\b(neighbors?|regularization|initialization|tokenization|normalization|optimizer|analyze[sd]?|summarize[sd]?|generalization|labeled|behavior|modeling)\b"
    us_hits = re.findall(us_words, cleaned, flags=re.I)
    assert not us_hits, f"US English spellings detected outside code/verbatim: {us_hits}"
    print("[PASS] main.tex: 0 forbidden tokens, 0 US prose spellings.", flush=True)


def audit_latex_build() -> None:
    log_path = TEX_DIR / "main.log"
    aux_path = TEX_DIR / "main.aux"
    assert log_path.exists(), "main.log missing - compile main.tex first"
    log = log_path.read_text(encoding="utf-8", errors="ignore")
    assert "Undefined control sequence" not in log, "Undefined control sequence in main.log"
    assert "There were undefined references" not in log, "Undefined references in main.log"
    assert "Warning: Citation" not in log and "LaTeX Warning: Citation" not in log, "Undefined citation warning in main.log"
    overfull_tbl = [ln for ln in log.splitlines() if "Overfull \\hbox" in ln]
    assert not overfull_tbl, f"Overfull hbox warnings detected in main.log: {overfull_tbl[:5]}"

    # Extract section/appendix page numbers from main.aux
    aux = aux_path.read_text(encoding="utf-8")
    app_pages = []
    for line in aux.splitlines():
        m_sec = re.match(r"\\@writefile\{toc\}\{\\contentsline \{section\}\{(?:\\numberline \{([IVX]+)\}|Appendix(?:\\nobreakspace\s+|\s+)([A-L]):).*\}\{(\d+)\}", line)
        if m_sec:
            tag = m_sec.group(1) or m_sec.group(2)
            print(f"  TOC {tag}: page {m_sec.group(3)}")
            if m_sec.group(2):
                app_pages.append(int(m_sec.group(3)))
        m_ref = re.match(r"\\newlabel\{sec:([^}]+)\}\{\{[^}]*\}\{(\d+)\}", line)
        if m_ref:
            print(f"  Label sec:{m_ref.group(1)} -> page {m_ref.group(2)}")
    m_ai_lbl = re.search(r"\\newlabel\{sec:ai_usage\}\{\{[^}]*\}\{(\d+)\}", aux)
    m_ai_toc = re.search(r"\\@writefile\{toc\}\{\\contentsline \{section\}\{AI Usage Declaration\}\{(\d+)\}", aux)
    ai_page = int((m_ai_lbl or m_ai_toc).group(1)) if (m_ai_lbl or m_ai_toc) else None

    log_flat = log.replace("\r", "").replace("\n", "")
    m_pages = re.search(r"Output written on main\.pdf \((\d+) pages", log_flat)
    total_pages = int(m_pages.group(1)) if m_pages else None
    print(f"[PASS] LaTeX build clean: total={total_pages} pages, AI Declaration page={ai_page}, Appendices A-L pages={app_pages}", flush=True)
    assert ai_page is not None and ai_page <= 8, f"Main body (incl. AI Declaration) missing label or exceeded 8.00 pages (page={ai_page})"
    assert len(app_pages) == 12, f"Expected 12 Appendices A-L, found {len(app_pages)}: {app_pages}"
    assert app_pages == list(range(app_pages[0], app_pages[0] + 12)), f"Appendices A-L not exact 1-page-per-appendix: {app_pages}"
    assert total_pages == app_pages[-1], f"Last Appendix overflowed: last app page={app_pages[-1]} vs total={total_pages}"


def audit_numbers() -> None:
    tex = (TEX_DIR / "main.tex").read_text(encoding="utf-8")
    truth = json.loads((P2_DIR / "Phase2_Single_Source_of_Truth.json").read_text(encoding="utf-8"))
    ot = truth["official_test"]
    required_vals = [
        "90.17", "89.92", "90.15", "89.64", "89.12", "87.79", "85.65", "91.50",
        "95.04", "95.01", "95.08", "94.84", "94.09", "93.47", "90.87", "96.10",
    ]
    missing = [v for v in required_vals if v not in tex]
    assert not missing, f"Expected verified Official Test percentages missing from main.tex: {missing}"
    # Verify B77 & C150 RNML v2 3-seed means match JSON to 2 decimals
    b77_v2 = sum(ot["banking77"]["rnml_v2"][s]["accuracy"] for s in ("42", "123", "456")) / 3 * 100
    c150_v2 = sum(ot["clinc150"]["rnml_v2"][s]["accuracy"] for s in ("42", "123", "456")) / 3 * 100
    assert f"{b77_v2:.2f}" in tex and f"{c150_v2:.2f}" in tex
    print(f"[PASS] Numeric traceability verified (B77 v2={b77_v2:.2f}%, C150 v2={c150_v2:.2f}%).", flush=True)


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

        # Test locate_notebook fallback in isolated renamed directory for 11_RNML & 12_RNML
        for orig_rnml, ren_rnml, expected_rows in [
            ("11_RNML_banking77.ipynb", "StudentName_12345678_RNML_banking77.ipynb", 3080),
            ("12_RNML_clinc150.ipynb", "StudentName_12345678_RNML_clinc150.ipynb", 4500),
        ]:
            nb = nbformat.read(stage / ren_rnml, as_version=4)
            c2 = "".join(nb.cells[2]["source"])
            assert "DATASET" in c2 and str(expected_rows) in c2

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
    audit_latex_build()
    audit_numbers()
    audit_renamed_staging()
    print("ALL PHASE 4 AUDITS PASSED.", flush=True)


if __name__ == "__main__":
    main()
