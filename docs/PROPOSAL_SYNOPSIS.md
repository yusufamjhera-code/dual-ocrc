# Capstone Project Proposal & Synopsis (VIT Chennai · MCA Final Semester)

## Working Title
**DUAL-OCRC: Unsupervised Dual-Shift Ordinal Mondrian Conformal Risk Control for Safe Cross-Clinic Diabetic Retinopathy Screening**

- **Student Mode:** Solo MCA Capstone Project (Final Semester)
- **Primary Journal Target:** *IEEE Access*
- **Alternative SCIE/Scopus Targets:** *Biomedical Signal Processing and Control* (Elsevier), *Computers in Biology and Medicine* (Elsevier), *Medical & Biological Engineering & Computing* (Springer), *Engineering Applications of Artificial Intelligence* (Elsevier)
- **Compute Setup:** Kaggle GPU (one-time backbone extraction → `.npz`) + **MacBook Air M4 (16 GB unified RAM, 512 GB SSD)** for all calibration, ablations, statistics, plots, and offline demo.

---

## 1. Abstract / Problem Statement
Deep learning models for automated diabetic retinopathy (DR) grading achieve strong accuracy inside their training distribution, yet degrade silently when deployed across clinics with different fundus cameras, lighting/blur conditions (**covariate shift**), and disease prevalences (**label shift**). Worse, recent leave-one-domain-out benchmarks report a ceiling around **0.761 mean QWK** across six public DR cohorts (Zhang, Xiong, Zhu, Yang, Zhu, Lu, Qu, Zhong, Zheng, Huo, and Zhao 2026b), while published international grading schemes disagree on referral decisions for up to **26.8%** of decided DDR eyes (Rovai and Rovai 2026).

Standard conformal prediction (CP) offers distribution-free coverage guarantees, but fails under three simultaneous real-world clinical conditions:
1. **Broken exchangeability across clinics:** Camera and prevalence shifts invalidate calibration thresholds computed on the source hospital.
2. **Minority-class under-coverage:** Marginal coverage (e.g., 90–95% on average) masks severe under-coverage on rare, sight-threatening **Severe NPDR (Grade 3)** and **Proliferative DR (Grade 4)** cases.
3. **Unordered prediction sets and symmetric risk:** Unconstrained CP can output clinically nonsensical disjoint sets such as `{No DR, Proliferative DR}` and treats missing blindness-risk DR identically to minor over-referral.

**DUAL-OCRC** addresses all three gaps **without requiring labeled calibration images from the new target clinic**, coupling unsupervised shift correction, contiguous ordinal intervals with asymmetric clinical cost, class-conditional (Mondrian) quantiles with rare-class shrinkage, and an explicit image-quality/gradability deferral gate for human-in-the-loop screening.

---

## 2. Research Objectives
1. **Design an Ordinal Asymmetric Nonconformity Score** producing guaranteed *contiguous* DR severity intervals $[l, u] \subseteq \{0, 1, 2, 3, 4\}$ that penalize under-grading referable/sight-threatening DR ($y \ge 2$ and $y \ge 3$) more heavily than over-grading.
2. **Formulate Label-Free Dual-Shift Calibration** combining clipped regularized density-ratio covariate-shift weights $w(x)$ (computed on frozen vision embeddings of source vs. unlabeled target-clinic images) with **Mondrian (class-conditional) quantile calibration** plus EM/BBSE target class-prior estimation for marginal clinical risk weighting.
3. **Integrate a Quality-Gated 3-Tier Selective Referral Policy** using DDR's real *ungradable* subset and controlled blur/illumination degradation to route every scan to:
   - `AUTO_CLEAR` (gradable & interval strictly within `{0, 1}`)
   - `AUTO_REFER` (interval strictly within `{2, 3, 4}`)
   - `DEFER_OPHTHALMOLOGIST` (ungradable, out-of-distribution, or borderline/wide interval crossing the `{1, 2}` referable threshold)
4. **Benchmark Rigorously Against Late-2026 SOTA** across **3 diverse backbone families** (`ConvNeXt-Tiny`, `Swin-Tiny`, `DINOv2-Small/Base`) and **5 multi-country public cohorts** (including Indian cohorts **APTOS 2019** and **IDRiD**), reporting multi-seed statistical significance (Wilcoxon signed-rank & bootstrap 95% CIs) and explicit **failure-mode analyses**.

---

## 3. Core Mathematical Formulation

Let $D_{\text{cal}} = \{(x_i, y_i)\}_{i=1}^{n}$ denote the labeled source-clinic calibration set and $D_{\text{tgt}} = \{x'_j\}_{j=1}^{m}$ denote an **unlabeled** batch from the target clinic, with ordinal grades $y \in \{0, 1, 2, 3, 4\}$ (`0`: No DR, `1`: Mild, `2`: Moderate, `3`: Severe, `4`: Proliferative).

### 3.1 Density-Ratio Covariate Shift Weighting
Given frozen normalized embeddings $z = \phi(x)$, fit a regularized binary domain classifier estimating $\hat{p}(D = 1 \mid z)$ where $D=0$ denotes source and $D=1$ denotes target. By Bayes' rule under empirical priors $n/m$:
$$w(x) = \operatorname{clip}\!\left(\frac{n}{m} \cdot \frac{\hat{p}(D = 1 \mid z)}{1 - \hat{p}(D = 1 \mid z)},\; w_{\min},\; w_{\max}\right)$$
We monitor **Kish's Effective Sample Size**: $\text{ESS} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2}$ to diagnose weight collapse under extreme domain shift.

### 3.2 Label Shift & Honest Identifiability Caveat
Under **Mondrian (class-conditional)** calibration, per-class coverage $P(Y \in \hat{S}(X) \mid Y = y) \ge 1 - \alpha$ is structurally invariant to label-prior shift $\pi_{\text{tgt}}(y) \neq \pi_{\text{src}}(y)$. To evaluate and control *marginal* target clinical risk (e.g., expected referable-DR false-negative cost), we additionally estimate target class priors $\hat{\pi}_{\text{tgt}}(y)$ via Saerens–Latinne–Decaestecker EM (or BBSE).

> **Explicit Methodological Caveat (for peer review):** Joint, unrestricted covariate shift and label shift are not uniquely identifiable from unlabeled target inputs alone. Our method operates under the practical approximation of class-conditioned feature shift corrected via regularized embedding odds ratios, with explicit stress tests evaluating when density-ratio weighting degrades (low ESS, tiny target batch size $m$, or severe blur shift).

### 3.3 Ordinal Contiguous Interval Score & Asymmetric Cost
Around the predicted probability distribution $\hat{p}(y \mid x)$, let $m(x) = \arg\max_y \hat{p}(y \mid x)$ (or expected ordinal mode). We grow the **shortest contiguous interval** $[l, u]$ containing $m(x)$ by greedily adding the adjacent boundary label with highest *cost-adjusted* probability mass, yielding a nested sequence of intervals from which each true label $y$ receives its ordinal nonconformity score $s(x, y)$ (weighted by an asymmetric false-negative multiplier $c_{y, \hat{y}} \ge 1$ when $y \ge 2$ and $\hat{y} < y$).

### 3.4 Weighted Mondrian Quantiles with Rare-Class Shrinkage
For each class $y$, compute the weighted $(1-\alpha)$-quantile $\hat{q}_y$ over $\{s(x_i, y_i) : y_i = y\}$ using normalized weights $\tilde{w}_i$. Because rare classes (Grades 3–4) can have small $n_y$, we apply **finite-sample shrinkage** toward the weighted pooled quantile $\hat{q}_{\text{pool}}$:
$$\hat{q}^{\text{shrunk}}_y = \frac{n_y^{\text{eff}}}{n_y^{\text{eff}} + \lambda}\,\hat{q}_y + \frac{\lambda}{n_y^{\text{eff}} + \lambda}\,\hat{q}_{\text{pool}}$$
where $n_y^{\text{eff}}$ is class-conditional ESS and $\lambda \ge 0$ is tuned on a source validation split.

---

## 4. Public Datasets (Multi-Country External Validation)
| Role | Dataset | Region | Purpose |
| :--- | :--- | :--- | :--- |
| Source (Train + Cal) | **EyePACS** (resized 512px) | USA | Large-scale training & source calibration |
| Target 1 | **APTOS 2019** (Aravind Eye Hospital) | **India** | Real Indian camera & population shift |
| Target 2 | **IDRiD** | **India** | Secondary Indian clinical external cohort |
| Target 3 | **Messidor-2** | France | Cross-continent multi-device stress test |
| Target 4 | **DDR** | China | External DR shift + **real ungradable scans** |

---

## 5. Experimental Design & Baselines
- **3 Backbones (Model-Agnostic Validation):** `ConvNeXt-Tiny`, `Swin-Tiny`, `DINOv2-Small` (all open, ungated `timm` weights).
- **Baselines:**
  1. Softmax Thresholding
  2. Temperature Scaling
  3. Standard Split CP (LAC / APS)
  4. Ordinal CP (*unweighted*, incl. comparison to `LMO-CPS` fragmentation vs. $M=1$ contiguity)
  5. Vanilla Mondrian CP (*unweighted*)
  6. Covariate-Weighted CP (*unordered, non-Mondrian*)
  7. Macro Mondrian CRC (*unweighted*, inspired by Combes, Coeurjolly, and Dervillé 2026)
  8. **Proposed: DUAL-OCRC** *(Ordinal + Asymmetric + Weighted Mondrian + Shrinkage + Quality Gate)*
- **Key Metrics:** Marginal Coverage, **Worst-Class Coverage (Grades 3–4)**, Average Set Size, Gap-Violation Rate (%), **Referable-DR False-Negative Rate (FNR)**, Ophthalmologist Workload Reduction (%), ECE, Weight ESS, and Wilcoxon signed-rank + 1,000× bootstrap 95% CIs over 10+ splits.
- **Ablations & Stress Tests:** Component-by-component ablation; prevalence sweep (Grades 3–4 from 2% → 20%); synthetic blur/low-illumination sweeps; target batch size $m \in \{50, 100, 250, 500, 1000\}$; `M=1` contiguous vs. multi-interval (`LMO-CPS`) trade-off.

---

## 6. Storage & Compute Plan (MacBook Air M4 · 16 GB / 512 GB)
- **Kaggle GPU (T4/P100):** One-time fine-tuning on EyePACS + forward-pass extraction on all 5 datasets → export compact `.npz` files (`embeddings`, `logits`, `labels`, `quality_scores`, `image_ids`). **Zero raw EyePACS stored locally.**
- **Local MacBook Air M4:** All calibration, baselines, shift sweeps, ablations, statistics, publication-grade PDF/PNG plots, and offline `Gradio`/`Streamlit` demo UI (**~2–6 GB total local footprint**, seconds to minutes per experiment).

---

## 7. Official VIT Chennai `PAMCA699` Execution Roadmap (Dec 20, 2026 → Mar 31, 2027)
| Review | Marks | Official Date | Mandatory Deliverables (Per PDF) | DUAL-OCRC Target Milestone |
| :--- | :---: | :---: | :--- | :--- |
| **Review I** *(Guide)* | **5** | Dec 7–11, 2026 *(confirm catch-up slot with guide immediately!)* | Title, Problem Statement, **≥10 papers**, Objectives, Proposed Solution, Dataset, Timeline | Present this synopsis + get **VTOP title approval + Guide Approval email** |
| **Review II** *(Panel 1)* | **20** | **Jan 25, 2027 (Mon)** | Guide mail snapshot, **≥20 reputed journal papers**, Themes/Gaps, Methodology *(adv/limit/risk/ethics/analysis)*, Student-drawn System Diagram, Module Algorithms, Paper status | Complete 20+ journal literature matrix + draw diagram in PPT/Word + start Kaggle `.npz` extraction |
| **Review III** *(Panel 2)* | **20** | **Mar 8, 2027 (Mon)** | **70% Implementation + Results** (tables, graphs, Equation Editor equations), Discussion, Paper status | All 3 backbones exported + real cross-dataset results for baselines + core `DUAL-OCRC` |
| **Review IV** *(Guide 2 + Draft)* | **5 + 25** | **Mar 22–26, 2027** | **100% Implementation**, **Plagiarism < 15%**, Approved Thesis Draft, **Journal Paper submission proof** | Complete stress tests/ablations/Wilcoxon tests + submit *IEEE Access* (or alternative SCIE/Scopus target) + thesis draft |
| **Review V** *(Panel 3 Final)* | **25** | **Mar 31, 2027 (Wed)** | Final PPT, 100% Implementation, Results, Paper submission proof | Final defense + live offline triage demo + hard-copy signed report |

> **Full Slide-by-Slide & Weekly Tracker:** See [`docs/PAMCA699_CHECKLIST.md`](PAMCA699_CHECKLIST.md).
