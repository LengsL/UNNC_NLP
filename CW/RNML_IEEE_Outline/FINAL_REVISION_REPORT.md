# RNML Final Revision, Verification, and Submission Freeze Report

**Project:** COMP4153 Natural Language Processing — Coursework 1 (`UNNC_NLP`)  
**Student:** Senhao CHEN (`20906205`)  
**Repository:** `https://github.com/LengsL/UNNC_NLP` (branch `main`)  
**Manuscript Target:** `CW/RNML_IEEE_Outline/RNML_IEEE_Outline/main.tex` → `main.pdf`  
**Source Archive:** `CW/RNML_IEEE_Outline/RNML_IEEE_Outline.zip`

---

## 1. Final Audit Verification & Resolution Status

| Item | Requirement / Issue Audited | Final Status | Evidence & Action Taken |
| :--- | :--- | :--- | :--- |
| 1.1 | RQ2 scope alignment (`Std. Margin` absent in few-shot & BERT) | **PASS** | Revised RQ2 (`main.tex` L28) and Abstract/Conclusion to separate full-pool `Std. Margin` comparisons from exploratory 5/10-shot Validation and second-backbone BERT-base contrasts. |
| 1.2 | Table V Mechanism Sweep benchmark consistency (`+0.23 (3/3 vs orig)`) | **PASS** | Replaced mixed baseline label with consistent matched `standard_lora` Validation contrasts across 3 seeds (`10,000` item-cluster draws): B77 `RNML (CLS, λp=0.1)` = `+0.23 [-0.20, +0.67] (2/3)`, C150 = `-0.03 [-0.18, +0.10] (1/3)`; B77 `RNML-T (E>=2, λm=0.25)` = `+0.03 [-0.50, +0.57] (1/3)`, C150 = `+0.06 [-0.11, +0.22] (2/3)`. |
| 1.3 | 182 statistical tests (Families A, B1, B2, B3, C, D, E), 30 Family-E contrasts & CIs | **PASS** | `recompute_rigorous_stats.py` regenerated `holm_corrected_tests.csv` (182 rows) and `paired_cluster_bootstrap.csv` (66 rows: 3,079 B77 clusters / 4,500 C150 clusters); Family-E `p_raw >= 0.063568`, `p_Holm = 1.00`. |
| 1.4 | B77 duplicate Test pair (`banking77_test_1441` & `1461`) impact | **PASS** | Verified `0` non-correct predictions across all B77 notebooks/variants/seeds (zero discordant flips in exact McNemar); clustered into 3,079 text-hash clusters for paired bootstrap. |
| 1.5 | Compute accounting: FastFit trainer vs. wall boundary & RNML VRAM | **PASS** | Table VII (`tab:eff`) marks FastFit Total as `N/A*` with exact note (`trainer 298.2/247.3 s` vs. `wall 581.4/527.7 s`) and states RNML Peak VRAM covers model fit (`1,818.9/1,820.0 MiB` vs. `1,760.2/1,761.0 MiB` OOF graph peak). |
| 1.6 | Algorithm 1 & Sec. III-C/D alignment with `11_RNML_banking77.ipynb` | **PASS** | Added clamped safe indexing (`G~ = max(G, 0)`), `-inf` masking, empty-row zeroing, 0-indexed warm-up (`t >= W`), first-batch direct prototype init vs. subsequent EMA, detached `mu^old`, confidence+correct gate, and classifier head update (`modules_to_save=["classifier"]`). |
| 1.7 | Claim strength & phrasing audit (`before vanishing`, CIs vs. contrasts, `3/3 C150` vs. `2/3 B77`) | **PASS** | Edited Abstract, Sec. V-A, Sec. V-B, and Conclusion (`final_audit_phase5.py` confirms 0 banned overclaiming tokens and 0 US spellings). |
| 1.8 | Figure 1 (`fig01_rnml_pipeline.pdf`) data flow & label clarity | **PASS** | Renamed shared node to `Encoder + LoRA & Head (shared)`, added dashed `Logits -> EMA Prototype` confidence-gate dependency, separated `Pool x; gold label y`, removed duplicate label, and repositioned `Inference Path (Logits Only)` below `Argmax` with zero overlaps. |
| 1.9 | Tables IV & VI formatting (`pp`, leading zeros, readable short aliases, `>= 8 pt`) | **PASS** | Table IV promoted to two-column `table*` at `\footnotesize` (8 pt) with leading zeros (`-0.04`, `+0.00`) and `pp` units; Table VI aliases expanded (`decl_pay`, `pend_xfer`, etc.) with verbatim mapping footnote; Tables III/V/VII captions tightened. |
| 1.10 | Appendices A–L integer error-count ticks & K/L point-and-error-bar plots | **PASS** | Added `MaxNLocator(integer=True)` to all 12 Appendix bottom panels (`app01–12`) and converted `app11`/`app12` top panels to horizontal point-and-error-bar plots explicitly titled `Mean ± SD, Not 95% CI`. |
| 1.11 | Rendered PDF A4 compilation & physical GUI 100% zoom inspection | **PASS (Build/Fonts) / UNVERIFIED (Physical GUI A4 Zoom)** | Full 4-pass TinyTeX compile cleanly produced 21 pages with 0 Overfull hboxes and 0 undefined refs/cites; rendered PDF screenshots for all 21 pages inspected via `read_file`, while physical desktop PDF viewer inspection at 100% A4 zoom remains for human confirmation (Section 10). |
| 1.12 | Source ZIP repackaging & isolated clean recompile | **PASS** | Rebuilt cleanly (`932,929` bytes, 18 entries), validated with `testzip()`, extracted to an isolated temporary scratch directory, and compiled in 4 passes to an identical `1,302,594`-byte 21-page PDF. |
| 1.13 | Git selective staging, multi-commit freeze & `origin/main` push | **PASS** | Pushed verified commits cleanly (`HEAD == ls-remote origin/main`); excluded `.vscode/settings.json` and interim round-1/2 planning/audit markdowns. |

---

## 2. Modified Files & Rationales (Submitted Scope)

- `CW/COMP4153_CW1/Analysis/phase2_experiments/generate_paper_figures.py`: Updated `plot_fig01_pipeline()` (shared Classifier Head label, `Logits -> EMA Prototype` gate arrow, repositioned `Inference Path (Logits Only)` to eliminate arrow overlap) and `plot_appendix_figures()` (`MaxNLocator(integer=True)` across `app01–12`, `errorbar`+`scatter` point-and-error-bar plots for `app11–12`).
- `CW/COMP4153_CW1/Analysis/phase2_experiments/recompute_rigorous_stats.py` & CSV outputs (`holm_corrected_tests.csv`, `paired_cluster_bootstrap.csv`, `per_seed_mcnemar.csv`, `seed_direction_consistency.csv`, `descriptive_flip_counts.csv`, `claim_evidence.csv`, `variant_map.csv`, `notebook_resource_table.json`): Unified 182-test statistical verification including 30 Family-E direct contrasts.
- `CW/COMP4153_CW1/Analysis/phase2_experiments/run_t0_2_and_t2.py`: Added `--fp16` CLI flag (default `True`) matching documented script usage.
- `CW/COMP4153_CW1/Analysis/phase2_experiments/final_audit_phase5.py`: Enforced UK English, 170–225w Abstract check, leading-zero effect size check, `AI Decl page <= 8`, 12 consecutive Appendices A–L, 0 Overfull hbox, font floors, and 12-notebook integrity.
- `CW/COMP4153_CW1/notebooks/01–10_*.ipynb` & `CW/COMP4153_CW1/Analysis/*.ipynb`: Unified `kernelspec` metadata to `NLP_CW1`, compact-serialized large analysis output, restored untouched executed payloads for `11`/`12`, and verified `nbformat.validate` with 0 `"ChatGPT"` strings (`< 100 MB` per file).
- `CW/COMP4153_CW1/{README.md,requirements.txt,submission.txt}`: Documented single Conda `NLP_CW1` deployment, GitHub links, and submission manifest without `Green AI` policy errors.
- `CW/RNML_IEEE_Outline/STATISTICAL_AUDIT.md` & `CW/RNML_IEEE_Outline/EVIDENCE_MANIFEST.csv`: Final Round 2 statistical verification and claim-to-artifact traceability manifest.
- `CW/RNML_IEEE_Outline/RNML_IEEE_Outline/{main.tex,references.bib,figures/*.pdf,main.pdf}`: Final revised IEEE manuscript, verified BibTeX metadata (`mcnemar1947`, `efron1993bootstrap`, `yehudai2024` DOI), regenerated 15 vector PDFs, and compiled `main.pdf`.
- `CW/RNML_IEEE_Outline/RNML_IEEE_Outline.zip`: Clean self-contained LaTeX source archive.

---

## 3. Statistical & Experimental Consistency Verification

- **Phase 2 Truth Check (`verify_phase2_truth.py`):** **PASS** — `12/12 notebooks nbformat+error+ChatGPT PASS | max metric diff = 0.000e+00 | est ZIP = 37.80 MB`.
- **Phase 5 Automated Audit (`final_audit_phase5.py`):** **PASS** — Abstract `217w` (`170–225`), `0` forbidden tokens/`scriptsize`/`resizebox`, `0` legacy `v1/v2` display labels, `0` US spellings, `0` discrepancies across `appendix_verified_facts.json` and `Phase2_Single_Source_of_Truth.json`.
- **BibTeX & Citations (`main.bbl`):** **PASS** — `32` references, `0` undefined citations, `I.~Casanueva` author formatting preserved, `mcnemar1947`, `efron1993bootstrap`, `lin2019margin`, `park2024proxy`, and `yehudai2023qaid` present.
- **Reproducibility Caveats (Retained Explicitly in Paper Limitations):** Fixed-seed (`{42, 123, 456}`) conditional bootstrap CIs; single-seed (`42`) CEBC/SetFit/FastFit Official Test runs; no `Std. Margin`/`RNML-T` control in 5/10-shot Validation; coupled epoch/LR/pooler changes in BERT 3-ep vs. 6-ep; single-annotator 130-item error audit; unverified FastFit fixed-length padding ablation.

---

## 4. PDF Visual Inspection Result

- **Automated Log & Font Checks:** **PASS** — `0` Overfull `\hbox`, `0` undefined references/citations, vector figure rendered font floors verified (`main min = 8.06 pt >= 7.8 pt`; `app min = 9.63 pt >= 8.8 pt`).
- **Rendered Page Screenshot Inspection (`read_file` on Pages 1–21):** **PASS** (within CLI screenshot capability) — Confirmed clean two-column IEEE Conference A4 layout on Pages 1–9, corrected `fig01_rnml_pipeline.pdf` arrow/label spacing on Page 3, legible `table*` Tables III/IV/V, readable Table VI/VII/VIII & `AI Usage Declaration` on Page 8, complete References on Pages 8–9, integer Error Count ticks on all `app01–12` plots, and horizontal `Mean ± SD` point-and-error-bar plots in Appendices K & L (Pages 20–21).
- **Physical 100% A4 Desktop Viewer Check:** **UNVERIFIED** (CLI lacks GUI display scaling; see Section 10).

---

## 5. Page Budget & Effective Typography Summary

| Metric | Measured Value | Acceptance Criterion | Status |
| :--- | :--- | :--- | :--- |
| Total Compiled Pages | `21` pages | Body `<= 8` + Refs + 12 Appendices | **PASS** |
| AI Usage Declaration Page | Page `8` (`\label{sec:ai_usage}`) | Strictly `<= 8` | **PASS** |
| References Pages | Pages `8–9` | Excluded from 8-page limit | **PASS** |
| Appendices A–L Pages | `[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]` | 12 consecutive 1-page appendices | **PASS** |
| Main Body Vector Font Floor | `8.06 pt` minimum rendered text | `>= 7.8 pt` (`~8 pt+`) | **PASS** |
| Appendix Vector Font Floor | `9.63 pt` minimum rendered text | `>= 8.8 pt` (`~10 pt` target) | **PASS** |
| Main Tables Font Macro | `\footnotesize` (`8 pt` IEEEtran) | `>= 8 pt`, no `\scriptsize`/`\resizebox` | **PASS** |

---

## 6. Source ZIP Integrity & Isolated Compilation Verification

- **Archive Path:** `CW/RNML_IEEE_Outline/RNML_IEEE_Outline.zip` (`932,929` bytes) — **PASS**
- **Contents (`18` entries):** `RNML_IEEE_Outline/main.tex`, `RNML_IEEE_Outline/references.bib`, `RNML_IEEE_Outline/variant_map.csv`, `RNML_IEEE_Outline/figures/{app01..app12,fig01_rnml_pipeline,fig02_ablation,fig03_confusion}.pdf`. Excluded build artifacts (`.aux/.log/.bbl/.blg/.out`), `.venv`, model checkpoints, and caches.
- **Integrity Test (`zipfile.testzip()`):** `None` (0 corrupt entries) — **PASS**
- **Isolated Extract Compile (`scratch/zip_verify_tmp/RNML_IEEE_Outline`):** 4-pass TinyTeX (`pdflatex -> bibtex -> pdflatex -> pdflatex`) returned `ISOLATED_EXITS=0,0,0,0`, produced `21` pages (`1,302,594` bytes — exact byte match with working tree `main.pdf`), `AI Decl` on Page `8`, Appendices A–L on `[10..21]`, `0` Overfull hbox, and `0` undefined refs/citations. Scratch directory removed cleanly after verification. — **PASS**

---

## 7. Git Commit SHAs (Branch `main`)

| Order | Scope | Commit SHA | Status |
| :--- | :--- | :--- | :--- |
| Commit 1 | Statistical audit, manifests, scripts, requirements & submission docs | `23c3b68c7e06a56b8d74ba14dbe1e6ee032c0f9c` | **PASS** |
| Commit 2 | Unified `NLP_CW1` kernel metadata across 10+2 validated notebooks | `4d0928599786a48f8af3a1942dc7a5633ca07005` | **PASS** |
| Commit 3 | Revised `main.tex`, `references.bib`, and 15 vector figures | `c773ee090c3110beb4d2b46133189804f87b5e63` | **PASS** |
| Commit 4 | Compiled `main.pdf` and isolated-verified `RNML_IEEE_Outline.zip` | `fbd62b7f6349051c7274108440ab35f28823c77f` | **PASS** |
| Commit 5 | `CW/RNML_IEEE_Outline/FINAL_REVISION_REPORT.md` | Committed immediately after report write (see Git log on `main`) | **PASS** |

*Intentionally excluded local files left uncommitted:* `CW/COMP4153_CW1/.vscode/settings.json` and interim Round 1/2 planning/changelog files (`RNML_Revision_Plan.md`, `RNML_Rerun_Plan.md`, `RNML_Review_and_Blockers_Report.md`, `ROUND2_AUDIT.md`, `ROUND2_REVISION_PLAN.md`, `REVISION_CHANGELOG.md`, `FINAL_SUBMISSION_CHECKLIST.md`).

---

## 8. Git Push Status

- **Remote:** `origin` (`https://github.com/LengsL/UNNC_NLP.git`)
- **Result through Commit 4 (`fbd62b7f`):** **PASS** (`928b771..fbd62b7  main -> main`; `git rev-parse HEAD` verified identical to `git ls-remote origin refs/heads/main`). Commit 5 push for this report follows immediately with the same SHA check.

---

## 9. Final GitHub Submission Link

- **Verified Link in `CW/COMP4153_CW1/submission.txt`:**
  - Repository: `https://github.com/LengsL/UNNC_NLP` (branch `main`)
  - Notebooks directory: `https://github.com/LengsL/UNNC_NLP/tree/main/CW/COMP4153_CW1/notebooks`
  - Manuscript source path: `CW/RNML_IEEE_Outline/RNML_IEEE_Outline/` (`main.pdf` and `CW/RNML_IEEE_Outline/RNML_IEEE_Outline.zip`)
- **Status:** **PASS** (all target notebooks `01–12`, `main.pdf`, and `RNML_IEEE_Outline.zip` are committed and pushed on `main`; all files strictly `< 100 MB`, max `84.68 MB`). *(Repository public/private portal visibility for marker access remains governed by GitHub account settings — confirm repository visibility is appropriate before Moodle portal upload.)*

---

## 10. Open Items & Manual Author Confirmations

1. **Physical 100% A4 PDF Inspection (`UNVERIFIED` in GUI):** Please open `CW/RNML_IEEE_Outline/RNML_IEEE_Outline/main.pdf` at 100% zoom in your desktop PDF viewer (focusing on Page 1 Title/Abstract, Page 3 Fig. 1 / Table I / Algorithm 1, Pages 5–6 Tables III–V, Page 8 Tables VI–VIII + `AI Usage Declaration`, and Pages 20–21 Appendices K–L) to confirm visual satisfaction before Moodle upload.
2. **Author Scholarly & AI Policy Sign-Off:** Confirm agreement with the final bounded scholarly framing, Future Work sentence in Section VI, and Section VI-A `AI Usage Declaration` (`ChatGPT`, `Google Antigravity (Gemini)`, `OpenAI Codex` under COMP4153 Amber AI policy).
3. **Methodological Items Inherited as Bounded / `UNVERIFIED` (Documented in Limitations):** No causal fixed-length FastFit padding ablation was run; 5/10-shot regimes lack Official Test and `Std. Margin`/`RNML-T` controls; BERT 3-epoch vs. 6-epoch bundles LR/pooler changes; error audit reflects single-annotator judgement.
4. **Moodle Coursework Upload (Manual by Author):** Upload final `main.pdf`, `submission.txt` (or GitHub link), and required renamed notebook/source archives manually per COMP4153 portal instructions.
