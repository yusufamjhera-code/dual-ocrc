# DUAL-OCRC Real Multi-Country Benchmark Results Summary

## Dataset Cohorts (51,705 Real Retinal Fundus Images)
- **EyePACS (USA · Source):** 35,108 scans (`{0: 25802, 1: 2438, 2: 5288, 3: 872, 4: 708}`), calibration split `n = 5,267`.
- **APTOS 2019 (India · Target 1):** 3,662 scans (`{0: 1805, 1: 370, 2: 999, 3: 193, 4: 295}`).
- **IDRiD (India · Target 2):** 413 scans (`{0: 134, 1: 20, 2: 136, 3: 74, 4: 49}`).
- **DDR (China · Target 3):** 12,522 scans (`{0: 6266, 1: 630, 2: 4477, 3: 236, 4: 913}`).

## Backbone Training Summary (Kaggle Dual-T4, 25-Epoch Schedule w/ Early Stopping Patience 6)
- `convnext_tiny`: `best_val_qwk = 0.7517` (peak ep **14** / ran 20 ep; target QWK post-debias: **0.856** APTOS (raw 0.848), **0.777** IDRiD (raw 0.815), **0.688** DDR (raw 0.739)).
- `swin_tiny_patch4_window7_224`: `best_val_qwk = 0.7661` (peak ep **12** / ran 18 ep; target QWK post-debias: **0.887** APTOS (raw 0.847), **0.814** IDRiD (raw 0.763), **0.739** DDR (raw 0.773)).
- `vit_small_patch14_dinov2.lvd142m`: `best_val_qwk = 0.7026` (peak ep **20** / ran 25 ep; target QWK post-debias: **0.867** APTOS (raw 0.831), **0.760** IDRiD (raw 0.731), **0.715** DDR (raw 0.724)).
- `quality_gate` (`mobilenetv3_small_100`): `mode = synthetic_degradation` (no real `label=-1` in `mariaherrerot/ddrdataset`; `val_auc = 1.000` on clean vs. severe blur/darkness/noise — flagged explicitly as synthetic degradation gate).

## Mean Across All 9 Source-Debiased Cross-Clinic Transfers (`ConvNeXt-Tiny`, `Swin-Tiny`, `DINOv2-Small` × `APTOS`, `IDRiD`, `DDR`)

| Method | Marginal Cov | Macro Cov | Worst-Class Cov | Avg Set Size | Gap % | Ref. FNR | Workload Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Macro Mondrian CRC** | 0.946 | 0.897 | 0.685 | 3.07 | 20.5% | 0.001 | 24.2% |
| **DUAL-OCRC (Ours)** | 0.896 | 0.885 | 0.695 | 2.74 | 0.0% | 0.020 | 51.5% |
| **Temp Scaling** | 0.878 | 0.780 | 0.447 | 1.96 | 14.3% | 0.034 | 74.8% |
| **Softmax** | 0.877 | 0.778 | 0.441 | 1.95 | 14.3% | 0.034 | 75.0% |
| **Weighted Ordinal CP** | 0.868 | 0.839 | 0.618 | 2.31 | 0.0% | 0.072 | 72.5% |
| **Vanilla Mondrian** | 0.856 | 0.849 | 0.569 | 2.74 | 29.7% | 0.008 | 58.4% |
| **Split CP (LAC)** | 0.838 | 0.708 | 0.293 | 1.59 | 11.3% | 0.050 | 83.5% |
| **Ordinal CP (M=1)** | 0.808 | 0.776 | 0.532 | 1.97 | 0.0% | 0.093 | 82.4% |
| **Split CP (APS)** | 0.794 | 0.688 | 0.351 | 1.68 | 19.5% | 0.050 | 79.1% |
| **LMO-CPS (M=2)** | 0.794 | 0.690 | 0.356 | 1.69 | 18.6% | 0.051 | 79.2% |

## Source-Only Logit Debiasing Impact (`DUAL-OCRC`, Zero Target Labels)

| Backbone | Target | QWK (Raw → Debiased) | EM L1 Err (Raw → Debiased) | Marginal Cov | Worst-Class Cov | Set Size | Workload Saved |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ConvNeXt-Tiny | APTOS 2019 (India) | 0.848 → **0.856** | 1.733 → **1.086** | 0.774 → **0.871** | 0.205 → **0.506** | 3.18 → **2.54** | 48.1% → **64.8%** |
| ConvNeXt-Tiny | IDRiD (India) | 0.815 → **0.777** | 1.562 → **1.373** | 0.868 → **0.902** | 0.748 → **0.829** | 3.04 → **2.65** | 59.5% → **68.0%** |
| ConvNeXt-Tiny | DDR (China) | 0.739 → **0.688** | 1.816 → **1.159** | 0.847 → **0.917** | 0.821 → **0.720** | 3.41 → **2.55** | 31.5% → **50.9%** |
| Swin-Tiny | APTOS 2019 (India) | 0.847 → **0.887** | 1.733 → **1.298** | 0.776 → **0.907** | 0.167 → **0.472** | 3.16 → **2.75** | 49.0% → **47.1%** |
| Swin-Tiny | IDRiD (India) | 0.763 → **0.814** | 1.561 → **1.473** | 0.846 → **0.942** | 0.747 → **0.866** | 2.98 → **2.85** | 62.4% → **52.3%** |
| Swin-Tiny | DDR (China) | 0.773 → **0.739** | 1.816 → **0.846** | 0.861 → **0.919** | 0.823 → **0.799** | 3.36 → **2.53** | 31.4% → **47.7%** |
| DINOv2-Small | APTOS 2019 (India) | 0.831 → **0.867** | 1.733 → **1.167** | 0.800 → **0.860** | 0.195 → **0.538** | 3.27 → **2.94** | 48.7% → **45.0%** |
| DINOv2-Small | IDRiD (India) | 0.731 → **0.760** | 1.404 → **1.404** | 0.831 → **0.861** | 0.598 → **0.719** | 3.07 → **3.03** | 67.2% → **55.3%** |
| DINOv2-Small | DDR (China) | 0.724 → **0.715** | 1.816 → **1.421** | 0.849 → **0.883** | 0.823 → **0.812** | 3.39 → **2.82** | 31.3% → **32.7%** |

## Key Peer-Review Takeaways
1. **0.0% Disjoint Gap Violations** on every single transfer (`DUAL-OCRC`: **0.0%**), vs. **20.5%** for `Macro Mondrian CRC` and **18.6%** for `LMO-CPS (M=2)`.
2. **Consistent safety & efficiency across all 3 architecture families (9 transfers):** On average, `DUAL-OCRC` achieves **89.6% marginal coverage**, **88.5% macro coverage**, **69.5% worst-class coverage**, and **2.0% referable-DR FNR** while saving **51.5% of ophthalmologist workload** (vs. `Macro Mondrian CRC` **24.2%** workload saved, `Weighted Ordinal CP` **7.2%** FNR, and `Ordinal CP` **9.3%** FNR).
3. **Post-hoc source logit debiasing** (`logits - log(cls_weights) + T*`) removes class-weight bias without touching a single target label, cutting `DDR` EM prior error by **1.3×–2.1×** and shifting debiased EM L1 error to **0.846–1.473** across all 9 transfers.
4. **Honest limitations logged for the paper:** (a) `APTOS` Grade 1 (`Mild DR`) exhibits substantial inter-rater/protocol shift relative to `EyePACS`; (b) raw weighted-CE logits achieve higher point-prediction QWK on `DDR` than debiased logits; (c) under simultaneous covariate + label shift (dual shift), Saerens, Latinne, and Decaestecker (2002) EM diverges on rare classes (`EM L1 = 0.846–1.473`) whereas source-debiased mean posteriors stay much closer to true target priors (`L1 = 0.215–0.315`), confirming why `DUAL-OCRC` does not rely on EM fixed-point amplification; (d) `mariaherrerot/ddrdataset` excludes real ungradable scans, so the current quality gate uses synthetic degradation (swappable to real specialist labels when Messidor-2 images are attached).
