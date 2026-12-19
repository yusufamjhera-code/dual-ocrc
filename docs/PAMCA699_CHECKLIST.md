# VIT Chennai `PAMCA699` Compliance Checklist — DUAL-OCRC

> Extracted from your official **School of Computer Science and Engineering — MCA Guidelines for Internship-II / Dissertation-II (`PAMCA699`)** PDF (General / In-house Coordinator: **Dr. R. Kanniga Devi**).

---

## Critical Immediate Actions (Do This Week — Dec 20–24, 2026)
- [ ] **Check Review I status:** Official Review I window was **Dec 7–11, 2026 (5 marks)**. Contact your Guide immediately to confirm catch-up / mark entry if not already completed.
- [ ] **Get Guide Approval Email** (save a clean screenshot — **mandatory in Reviews II, III, IV, and V PPTs!**).
- [ ] **Get Project Title Approved in VTOP** by your Guide.
- [ ] **Weekly Guide Sign-Off:** Show progress **every week** — PDF states reviewing without Guide approval results in **0 (ZERO) marks**.
- [ ] **Confirm target journal** (*IEEE Access* or alternative SCIE/Scopus target such as *Biomedical Signal Processing and Control* or *Computers in Biology and Medicine*) with your Guide.

---

## Non-Negotiable Course Rules
- **Individual work only** (confirmed — solo `DUAL-OCRC`).
- **No website / web app / mobile app projects** (confirmed — pure applied DL/ML research; any demo UI is purely an illustrative visualization of the trained framework).
- **Offline mode mandatory** for Reviews II, III, IV, and V *(Review I may be online/offline)*.
- **After every review (except Review I):** submit the **verified, Guide-signed hard-copy Progress Report** in person + **sign the attendance sheet** (otherwise review is incomplete).
- **Final Master Thesis:** LaTeX or Word format, **Plagiarism report < 15%**.
- **Publication proof:** Scopus-indexed Journal / Conference / Book Chapter / Patent **submission proof + Guide acknowledgment** attached to final report *(due by **Review IV: Mar 22–26, 2027**!)*.
- **PPT Formatting Mandates:**
  - **Slide 1:** `TITLE`, `REGNO`, `YOUR NAME`, and `GUIDE'S NAME` **with prefix `Dr.`**
  - **Proposed System Diagram:** **Must be drawn by you in Word or PPT** (do not paste an AI-generated image).
  - **All Equations:** **Must be typed using Word/PPT Equation Editor** (no screenshots/snapshots!).

---

## Official Review Dates & Slide-by-Slide Checklist

### Review I — Guide Review 1 *(5 marks · Dec 7–11, 2026)*
- [ ] Title, Reg No, Name, `Dr.` Guide Name
- [ ] Problem Statement
- [ ] Literature Review (**≥10 papers** from reputed Journals/Conferences)
- [ ] Research Objectives
- [ ] Proposed Solution (`DUAL-OCRC`)
- [ ] Dataset Description (EyePACS, APTOS 2019, IDRiD, Messidor-2, DDR)
- [ ] Timeline

### Review II — Panel Review 1 *(20 marks · **Jan 25, 2027 — Mon**)*
- [ ] Slide 1: Title, Reg No, Name, `Dr.` Guide Name
- [ ] Introduction: Statement of Problem/Challenges + Background, Context & Significance
- [ ] **Guide Approval mail snapshot**
- [ ] Literature Review: **≥20 papers from reputed journals** *(strictest requirement on page 3!)* + Themes Discovered + Gaps Identified
- [ ] Research Objectives
- [ ] Methodology:
  - [ ] Modules / Algorithms / Protocols
  - [ ] Data Collection Strategy: **Advantages**, **Limitations**, **Potential Risks**
  - [ ] **Ethical Issues** *(note: all 5 DR datasets are public, de-identified/anonymized retrospective benchmarks released for research — zero new human-subject collection, proper license attribution, and explicit clinical disclaimer: decision-support research only, not autonomous diagnosis!)*
  - [ ] Data Analysis Approaches (cross-dataset splits, Wilcoxon, bootstrap 95% CIs, ESS)
- [ ] Proposed System: Intro (1 slide) + **Student-drawn PPT/Word System Diagram** (1 slide) + List of modules (1 slide) + Module-by-module Algorithm explanation (3–6 slides)
- [ ] What is to be done next (1 slide) + Research Paper Status + References

### Review III — Panel Review 2 *(20 marks · **Mar 8, 2027 — Mon**)*
- [ ] Slide 1 + Guide Approval mail snapshot + Intro + Problem + Objectives
- [ ] Proposed System (Intro, PPT/Word Diagram, Modules, Algorithms)
- [ ] **70% Implementation & Results** (Word/Excel tables, charts, **Equation Editor equations**, Findings, Interpretation & Discussion — 1–4 slides)
  - *Target:* EyePACS/APTOS/IDRiD/Messidor-2/DDR `.npz` extracted; baselines + core `DUAL-OCRC` evaluated on real data!
- [ ] Remaining work + Research Paper Status + References
- [ ] Signed hard-copy Progress Report + Attendance sheet

### Review IV — Guide Review 2 & Thesis Draft *(5 + 25 = 30 marks · **Mar 22–26, 2027**)*
- [ ] **Thesis Draft Submission:** **Plagiarism report < 15%** + Guide-approved final report
- [ ] **100% Implementation & Final Results** (all ablations, shift sweeps, `LMO-CPS` comparison, quality gate, failure modes)
- [ ] **Journal Paper submission proof** *(receipt/screenshot + Guide acknowledgment!)*
- [ ] Conclusion & Future Work + Guide Approval mail snapshot + References
- [ ] Signed hard-copy Progress Report + Attendance sheet

### Review V — Panel Review 3 / Final *(25 marks · **Mar 31, 2027 — Wed**)*
- [ ] Final PPT matching Review IV sections + 100% Implementation + Final Results
- [ ] Live offline code/demo ready (local MacBook Air M4)
- [ ] Paper submitted/published proof + Guide Approval mail snapshot + References
- [ ] Signed hard-copy Progress Report + Attendance sheet

---

## Compressed Weekly Progress Log Template (Paste into VIT Weekly Report PDF)

| Week | Dates | Planned Task | Status | Guide Sign |
| :---: | :--- | :--- | :---: | :---: |
| 1 | Dec 20–26, 2026 | Finalize title in VTOP, Guide approval mail, collect 10+ DR/CP journal papers | Pending | |
| 2 | Dec 27–Jan 2, 2027 | Expand literature matrix to **20+ reputed journal papers**, map themes & gaps | Pending | |
| 3 | Jan 3–9, 2027 | Prepare Kaggle notebooks & verify dataset licenses (EyePACS, APTOS, IDRiD, Messidor-2, DDR) | Pending | |
| 4 | Jan 10–16, 2027 | Draw System Diagram in PPT/Word, type equations in Equation Editor, prepare Review II deck | Pending | |
| 5 | Jan 17–24, 2027 | Rehearse Review II + Guide pre-check + finalize 20-paper survey (**Review II: Jan 25**) | Pending | |
| 6 | Jan 26–Feb 1, 2027 | Train/extract `ConvNeXt-Tiny` `.npz` on Kaggle GPU (source + 4 targets) | Pending | |
| 7 | Feb 2–8, 2027 | Train/extract `Swin-Tiny` & `DINOv2-Small` `.npz` + DDR gradability head | Pending | |
| 8 | Feb 9–15, 2027 | Run all baselines & `DUAL-OCRC` on real cross-clinic splits | Pending | |
| 9 | Feb 16–22, 2027 | Generate initial results tables, coverage plots & error analyses | Pending | |
| 10 | Feb 23–Mar 1, 2027 | Build Review III PPT (**70% implementation + Equation Editor math**) | Pending | |
| 11 | Mar 2–7, 2027 | Guide pre-check & finalize (**Review III: Mar 8**) | Pending | |
| 12 | Mar 9–15, 2027 | Finish stress tests (blur/prevalence/batch size), ablations, Wilcoxon CIs, start paper draft | Pending | |
| 13 | Mar 16–21, 2027 | Complete LaTeX paper, **submit to journal**, run plagiarism check (**<15%**), build thesis draft | Pending | |
| 14 | Mar 22–26, 2027 | **Review IV (Guide + Thesis Draft + Paper Submission Proof)** | Pending | |
| 15 | Mar 27–31, 2027 | Polish final deck & offline demo (**Review V Final Panel: Mar 31**) | Pending | |
