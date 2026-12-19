# DUAL-OCRC

**Unsupervised Dual-Shift Ordinal Mondrian Conformal Risk Control for Safe Cross-Clinic Diabetic Retinopathy Screening**

Solo MCA Capstone Project (VIT Chennai · Final Semester) · Target: *IEEE Access* (Alternative SCIE/Scopus: *Biomedical Signal Processing and Control* / *Computers in Biology and Medicine*).

## Repository Layout
```text
├── configs/default.yaml              # Experiment & conformal hyperparameters
├── docs/
│   ├── PROPOSAL_SYNOPSIS.md          # VIT Chennai Review-0 / guide synopsis
│   └── LITERATURE_MATRIX.md          # Verified late-2026 anchor papers (TAAFT/arXiv)
├── scripts/
│   ├── kaggle_extract_embeddings.py  # Kaggle GPU exporter -> compact .npz files
│   └── run_synthetic_demo.py         # Fast local CPU smoke test (synthetic shift only)
├── src/dual_ocrc/
│   ├── shifts.py                     # Out-of-fold density ratio w(x), ESS, EM label-shift priors
│   ├── conformal.py                  # LAC, APS, Mondrian, Ordinal CP, DUAL-OCRC & 3-tier triage
│   └── metrics.py                    # Coverage, worst-class, FNR, workload, Wilcoxon & bootstrap CIs
└── tests/
    └── test_dual_ocrc.py             # Unit tests for mathematical & routing invariants
```

## Quick Start (MacBook Air M4)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run unit tests
python3 -m unittest discover -s tests -v

# Run synthetic cross-clinic shift smoke test (NOT real dataset results)
python3 scripts/run_synthetic_demo.py
```

## Data Workflow (Keeps Local SSD Under ~6 GB)
1. Run `scripts/kaggle_extract_embeddings.py` on **Kaggle Notebooks (GPU)** across EyePACS, APTOS 2019, IDRiD, Messidor-2, and DDR.
2. Download only the compact `.npz` files (`embeddings`, `logits`, `labels`, `quality_scores`) into `artifacts/`.
3. Run all conformal baselines, **DUAL-OCRC**, ablations, and statistical tests locally on your MacBook Air M4 CPU in seconds.
