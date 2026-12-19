# Literature Review Matrix — DUAL-OCRC (ASA 7th Edition Style)

> **Verification Guarantee:** Every paper below is a genuine, published peer-reviewed article/conference paper or verified arXiv preprint with exact authors, year, venue, volume/issue/pages, and DOI/identifier checked against live scholarly metadata. No fabricated references.

---

## Verified Literature Table (12 Genuine Papers — ASA In-Text Citations)

| ASA In-Text Citation | Full Title | Venue | Source ID / DOI | Core Contribution | Limitation / Gap Addressed by DUAL-OCRC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| (Saerens, Latinne, and Decaestecker 2002) | Adjusting the Outputs of a Classifier to New A Priori Probabilities: A Simple Procedure | *Neural Computation* 14(1):21–41 | [doi:10.1162/089976602753284446](https://doi.org/10.1162/089976602753284446) | EM algorithm adjusting classifier posteriors to shifted target class priors without labels. | Handles label shift only; ignores camera/feature covariate shift and uncertainty sets. |
| (Gulshan, Peng, Coram, Stumpe, Wu, Narayanaswamy, Venugopalan, Widner, Madams, Cuadros, Kim, Raman, Nelson, Mega, and Webster 2016) | Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs | *JAMA* 316(22):2402–2410 | [doi:10.1001/jama.2016.17216](https://doi.org/10.1001/jama.2016.17216) | Landmark CNN validation for DR detection from retinal fundus photographs. | Outputs point probabilities only; degrades under uncalibrated cross-clinic shift. |
| (Porwal, Pachade, Kamble, Kokare, Deshmukh, Sahasrabuddhe, and Meriaudeau 2018) | Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research | *Data* 3(3):25 | [doi:10.3390/data3030025](https://doi.org/10.3390/data3030025) | Indian clinical DR dataset (516 images) with grading and pixel-level lesion annotations. | Small sample; serves as external Indian target validation cohort. |
| (Li, Gao, Wang, Guo, Liu, and Kang 2019) | Diagnostic Assessment of Deep Learning Algorithms for Diabetic Retinopathy Screening | *Information Sciences* 501:511–522 | [doi:10.1016/j.ins.2019.06.011](https://doi.org/10.1016/j.ins.2019.06.011) | DDR benchmark (13,673 images) including real ungradable fundus scans and lesion masks. | Evaluates static classifiers; no conformal deferral or shift-weighted risk control. |
| (Tibshirani, Barber, Candès, and Ramdas 2019) | Conformal Prediction Under Covariate Shift | *NeurIPS* 32:2526–2536 | [NeurIPS 2019](https://papers.nips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html) | Likelihood-ratio weighted Split CP preserving coverage under covariate shift. | Pure covariate shift only; unordered, non-Mondrian, no quality gate. |
| (Romano, Sesia, and Candès 2020) | Classification with Valid and Adaptive Coverage | *NeurIPS* 33:3581–3591 | [NeurIPS 2020](https://papers.nips.cc/paper/2020/hash/244edd7e85dc81602b7615cd705545f5-Abstract.html) | Adaptive Prediction Sets (APS) yielding instance-adaptive uncertainty sets. | Unordered sets allow invalid gaps (e.g., `{0, 4}`); breaks under clinic shift. |
| (Lu, Angelopoulos, and Pomerantz 2022) | Improving Trustworthiness of AI Disease Severity Rating in Medical Imaging with Ordinal Conformal Prediction Sets | *MICCAI* 2022, pp. 545–554 | [doi:10.1007/978-3-031-16452-1_52](https://doi.org/10.1007/978-3-031-16452-1_52) | Contiguous ordinal APS intervals for medical disease severity rating. | No shift weighting, Mondrian rare-class protection, or quality gate. |
| (Angelopoulos, Bates, Fisch, Lei, and Schuster 2024) | Conformal Risk Control | *ICLR* 2024 | [arXiv:2208.02814](https://arxiv.org/abs/2208.02814) | Generalizes CP to bound expected value of any monotone clinical loss function. | Marginal control under exchangeability; hides minority-class shift failures. |
| (Combes, Coeurjolly, and Dervillé 2026) | Macro Mondrian Conformal Risk Control | arXiv preprint (Oct. 2026) | [arXiv:2610.35035](https://arxiv.org/abs/2610.35035) · [TAAFT](https://theresanaiforthat.com/paper/macro-mondrian-conformal-risk-control/?ref=mcp) | Group-reweighted CRC controlling rare-class risk under class imbalance (segmentation). | Assumes exchangeability; not ordinal DR intervals, shift adaptation, or selective triage. |
| (Rovai and Rovai 2026) | One Scale, Four Texts: Gaps, Overlaps and Silent Repairs in Published Grading Schemes | arXiv preprint (Nov. 2026) | [arXiv:2611.06569](https://arxiv.org/abs/2611.06569) · [TAAFT](https://theresanaiforthat.com/paper/one-scale-four-texts-gaps-overlaps-and-silent-repairs-in-published-grading-schemes/?ref=mcp) | Formal SMT/OWL audit finds 26.8% referral disagreement on decided DDR eyes across DR scales. | Diagnoses guideline ambiguity — motivates safe interval predictions over forced single labels. |
| (Zhang, Wang, Shi, and Yan 2026a) | Beyond Unimodality: Length-Minimizing Ordinal Conformal Prediction Sets with Controlled Fragmentation | arXiv preprint (Dec. 2026) | [arXiv:2612.20524](https://arxiv.org/abs/2612.20524) · [TAAFT](https://theresanaiforthat.com/paper/beyond-unimodality-length-minimizing-ordinal-conformal-prediction-sets-with-controlled-fragmentation/?ref=mcp) | Length-optimal ordinal CP sets with hard budget of at most *M* contiguous intervals (`LMO-CPS`). | Assumes exchangeability only; no cross-clinic shift weighting or clinical asymmetry. |
| (Zhang, Xiong, Zhu, Yang, Zhu, Lu, Qu, Zhong, Zheng, Huo, and Zhao 2026b) | Look at What Matters: Learning Lesion Prototypes from Severity Labels for Domain-Generalized Diabetic Retinopathy Grading | arXiv preprint (Nov. 2026) | [arXiv:2611.33671](https://arxiv.org/abs/2611.33671) · [TAAFT](https://theresanaiforthat.com/paper/look-at-what-matters-learning-lesion-prototypes-from-severity-labels-for-domain-generalized-diabetic-retinopathy-grading/?ref=mcp) | Additive lesion-prototype ordinal model across 6 DR datasets; 0.761 mean QWK (LODO). | Leaves ~24% residual QWK gap; no calibrated deferral or risk guarantees. |

---

## References (ASA 7th Edition — Alphabetical)

Angelopoulos, Anastasios N., Stephen Bates, Adam Fisch, Lihua Lei, and Tal Schuster. 2024. "Conformal Risk Control." *International Conference on Learning Representations (ICLR)*. arXiv:2208.02814.

Combes, Julien, Jean-Francois Coeurjolly, and Alexandre Dervillé. 2026. "Macro Mondrian Conformal Risk Control." arXiv preprint arXiv:2610.35035.

Gulshan, Varun, Lily Peng, Marc Coram, Martin C. Stumpe, Derek Wu, Arunachalam Narayanaswamy, Subhashini Venugopalan, Kasumi Widner, Tom Madams, Jorge Cuadros, Ramasamy Kim, Rajiv Raman, Philip C. Nelson, Jessica L. Mega, and Dale R. Webster. 2016. "Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs." *JAMA* 316(22):2402–2410. doi:10.1001/jama.2016.17216.

Li, Tao, Yingqi Gao, Kai Wang, Song Guo, Han-Ruo Liu, and Hong Kang. 2019. "Diagnostic Assessment of Deep Learning Algorithms for Diabetic Retinopathy Screening." *Information Sciences* 501:511–522. doi:10.1016/j.ins.2019.06.011.

Lu, Charles, Anastasios N. Angelopoulos, and Stuart Pomerantz. 2022. "Improving Trustworthiness of AI Disease Severity Rating in Medical Imaging with Ordinal Conformal Prediction Sets." Pp. 545–554 in *Medical Image Computing and Computer Assisted Intervention – MICCAI 2022*. Cham: Springer. doi:10.1007/978-3-031-16452-1_52.

Porwal, Prasanna, Samiksha Pachade, Ravi Kamble, Manesh Kokare, Girish Deshmukh, Vivek Sahasrabuddhe, and Fabrice Meriaudeau. 2018. "Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research." *Data* 3(3):25. doi:10.3390/data3030025.

Romano, Yaniv, Matteo Sesia, and Emmanuel J. Candès. 2020. "Classification with Valid and Adaptive Coverage." *Advances in Neural Information Processing Systems* 33:3581–3591.

Rovai, Elisa, and Fabio Rovai. 2026. "One Scale, Four Texts: Gaps, Overlaps and Silent Repairs in Published Grading Schemes." arXiv preprint arXiv:2611.06569.

Saerens, Marco, Patrice Latinne, and Christine Decaestecker. 2002. "Adjusting the Outputs of a Classifier to New A Priori Probabilities: A Simple Procedure." *Neural Computation* 14(1):21–41. doi:10.1162/089976602753284446.

Tibshirani, Ryan J., Rina Foygel Barber, Emmanuel J. Candès, and Aaditya Ramdas. 2019. "Conformal Prediction Under Covariate Shift." *Advances in Neural Information Processing Systems* 32:2526–2536.

Zhang, Zijian, Zichuo Wang, Yuanjie Shi, and Yan Yan. 2026a. "Beyond Unimodality: Length-Minimizing Ordinal Conformal Prediction Sets with Controlled Fragmentation." arXiv preprint arXiv:2612.20524.

Zhang, Ziyang, Juming Xiong, Yanfan Zhu, Yuechen Yang, Junchao Zhu, Zhengyi Lu, Chongyu Qu, Yiming Zhong, Yalin Zheng, Yuankai Huo, and He Zhao. 2026b. "Look at What Matters: Learning Lesion Prototypes from Severity Labels for Domain-Generalized Diabetic Retinopathy Grading." arXiv preprint arXiv:2611.33671.

---

*(Progress: **12 / 20+ verified papers** complete for Review I — add **8+ more** reputed journal papers in strict ASA style before **Review II on Jan 25, 2027**.)*

## Expansion Template (ASA Style)
| ASA In-Text Citation | Title | Venue | Source ID / DOI | Core Contribution | Gap Addressed by DUAL-OCRC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| — | *Add verified paper* | — | — | — | — |
