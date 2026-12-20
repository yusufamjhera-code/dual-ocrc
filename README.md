# DUAL-OCRC

**Unsupervised Dual-Shift Ordinal Mondrian Conformal Risk Control for Safe Cross-Clinic Diabetic Retinopathy Screening**

A reproducible research framework combining contiguous ordinal conformal intervals, minority-class Mondrian calibration with ESS shrinkage, unsupervised covariate-shift importance weighting, source-only post-hoc logit debiasing, and quality-gated 3-tier clinical triage across multi-country retinal fundus cohorts (**EyePACS**, **APTOS 2019**, **IDRiD**, **DDR**).

## Repository Layout
```text
├── configs/default.yaml                      # Experiment & conformal hyperparameters
├── docs/
│   └── LITERATURE_MATRIX.md                  # Verified literature matrix (ASA style)
├── outputs/master_results/                   # Aggregated real cross-clinic tables, summary & figures
├── notebooks/
│   └── DUAL_OCRC_Kaggle_Master.ipynb         # End-to-end Kaggle GPU training & export notebook
├── scripts/
│   ├── prepare_datasets.py                   # Harmonize EyePACS, APTOS, IDRiD, Messidor-2 & DDR CSVs
│   ├── train_backbone.py                     # Fine-tune ConvNeXt-Tiny, Swin-Tiny, DINOv2-Small (timm)
│   ├── train_quality_gate.py                 # Train DDR binary gradability gate (MobileNetV3)
│   ├── kaggle_extract_embeddings.py          # Export compact .npz (embeddings, logits, quality)
│   ├── run_benchmark.py                      # Full benchmark, ablations, stress tests & 6 figures
│   └── run_synthetic_demo.py                 # Fast synthetic smoke check
├── src/dual_ocrc/
│   ├── shifts.py                             # OOF density-ratio w(x), domain AUC, ESS, EM & BBSE
│   ├── conformal.py                          # Softmax, Temp Scaling, LAC, APS, Ordinal, LMO-CPS, Macro CRC, DUAL-OCRC
│   ├── data.py                               # Validated .npz loader, Ben Graham prep, corruptions, simulator
│   ├── metrics.py                            # Coverage, gaps, fragmentation, FNR, ECE, QWK, Wilcoxon & CIs
│   ├── experiments.py                        # Repeated cross-clinic benchmark, ablations & stress sweeps
│   └── plotting.py                           # 300 DPI PDF + PNG publication figure suite (6 figures)
└── tests/
    └── test_dual_ocrc.py                     # 10 unit & end-to-end integration tests
```

## Quick Start (Local)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run full unit & integration test suite
python3 -m unittest discover -s tests -v

# Run full end-to-end synthetic verification (tables + 6 PDF/PNG figures)
python3 scripts/run_benchmark.py --mode synthetic --out-dir outputs/synthetic_check
```

## Running on Real Multi-Country DR Cohorts
1. Open [`notebooks/DUAL_OCRC_Kaggle_Master.ipynb`](notebooks/DUAL_OCRC_Kaggle_Master.ipynb) on **Kaggle (GPU T4/P100)** and attach **EyePACS**, **APTOS 2019**, **DDR**, **Messidor-2**, and **IDRiD**.
2. Run all cells to train the 3 open `timm` backbones + DDR quality gate and export compact `.npz` files into `artifacts/`.
3. Run the full real-data suite locally on MacBook Air M4:
```bash
python3 scripts/run_benchmark.py --mode real \
    --source artifacts/eyepacs_cal_convnext_tiny.npz \
    --targets artifacts/aptos_convnext_tiny.npz artifacts/idrid_convnext_tiny.npz \
              artifacts/messidor2_convnext_tiny.npz artifacts/ddr_convnext_tiny.npz \
    --out-dir outputs/real_convnext_tiny
```
