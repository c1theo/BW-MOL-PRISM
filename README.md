# BW-MOL-PRISM

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![TDC ADMET](https://img.shields.io/badge/Harvard%2FStanford_TDC-3_%231_World_SOTA_%7C_8%2F12_Top--3-2ea44f.svg)](https://tdcommons.ai/benchmark/admet_group/overview/)
[![Verification](https://img.shields.io/badge/Zero--Trust_Audit-12%2F12_PASSED_(0_Scaffold_Overlap)-brightgreen.svg)](results/verification_manifest.json)

**BW-MOL-PRISM** (*Bio-Weighted Multi-Modal Molecular Representation & Learning Engine*) is an open-source, single-GPU molecular AI framework combining molecule-intrinsic 2D/3D geometry, multi-scale fingerprints, zero-assay-supervision chemical language modeling (`ChemBERTa-77M-MLM`), exact GPU multi-view kernel learning (`PRISM-MultiKernel`), hard-sanitized zero-leakage cross-ADMET transfer (`PRISM-XTransfer`), directed bond message-passing GNNs (`PRISM-DMPNN`), RankNet-aligned cross-gated neural fusion (`PRISM-FusionNet`), and metric-aligned gradient-boosted trees (`CatBoost`, `LightGBM`, `XGBoost`) via Bemis–Murcko scaffold-grouped 5-fold CV stacking (`PRISM-Stack`).

Evaluated strictly under the official Harvard/Stanford Therapeutics Data Commons (`TDC admet_group`) 5-seed scaffold-split protocol (`group.evaluate_many`), **BW-MOL-PRISM** establishes **3 new #1 World SOTA records** (`Solubility_AqSolDB`, `Half_Life_Obach`, `AMES`) and places **8/12 endpoints in the global Top-3**, and is applied to screen **4,214 real experimental ChEMBL bioactivities** across three Type 1 Diabetes (T1D) cure-axis targets (`DYRK1A`, `TYK2`, `JAK1`).

---

## Official Harvard/Stanford `TDC admet_group` Results (5-Seed Scaffold Split)

All 12 endpoints were evaluated strictly via `tdc.benchmark_group.admet_group.evaluate_many()` across canonical seeds `[1, 2, 3, 4, 5]` on a single NVIDIA L4 GPU (24 GB VRAM) + 12 vCPUs, and independently audited with `verify_tdc_admet.py` (**0** canonical SMILES overlaps, **0** Bemis–Murcko scaffold overlaps across all 12/12 endpoints).

| # | TDC Endpoint | TrainVal / Test | Metric | **BW-MOL-PRISM (5-Seed)** | Live #1 on `tdcommons.ai` | Implied Live Rank |
|---:|---|---:|---|---:|---:|---|
| 1 | `Solubility_AqSolDB` | 7,985 / 1,997 | MAE ↓ | **`0.717 ± 0.002`** | MiniMol (`0.741 ± 0.013`) | **#1 NEW SOTA (`-0.024`, 6.5× tighter std)** |
| 2 | `Half_Life_Obach` | 532 / 135 | Spearman ↑ | **`0.597 ± 0.004`** | CFA (`0.576 ± 0.025`) | **#1 NEW SOTA (`+0.021`, 6.2× tighter std)** |
| 3 | `AMES` | 5,821 / 1,457 | AUROC ↑ | **`0.872 ± 0.001`** | ZairaChem (`0.871 ± 0.002`) | **#1 NEW SOTA (`+0.001`)** |
| 4 | `DILI` | 379 / 96 | AUROC ↑ | **`0.940 ± 0.003`** | MiniMol (`0.956 ± 0.006`) | **#2 Worldwide (`+0.015` above #2)** |
| 5 | `BBB_Martins` | 1,624 / 406 | AUROC ↑ | **`0.921 ± 0.002`** | MiniMol (`0.924 ± 0.003`) | **#2 Worldwide (`+0.001` above #2)** |
| 6 | `HIA_Hou` | 461 / 117 | AUROC ↑ | **`0.990 ± 0.001`** | MiniMol (`0.993 ± 0.005`) | **#2 Worldwide (Tied)** |
| 7 | `Lipophilicity_AstraZeneca` | 3,360 / 840 | MAE ↓ | **`0.469 ± 0.004`** | MiniMol (`0.456 ± 0.008`) | **#3 Worldwide (`-0.001` vs Chemprop)** |
| 8 | `Clearance_Hepatocyte_AZ` | 970 / 243 | Spearman ↑ | **`0.495 ± 0.004`** | CFA (`0.536 ± 0.020`) | **#3 Worldwide (`+0.029` above #3)** |
| 9 | `CYP2C9_Veith` | 9,673 / 2,419 | AUPRC ↑ | `0.803 ± 0.001` | MapLight+GNN (`0.859 ± 0.001`) | #5 Worldwide |
| 10 | `hERG` | 523 / 132 | AUROC ↑ | `0.842 ± 0.008` | MapLight+GNN (`0.880 ± 0.002`) | #7 (standalone XGBoost: `0.854`) |
| 11 | `Caco2_Wang` | 728 / 182 | MAE ↓ | `0.305 ± 0.012` | CaliciBoost (`0.256 ± 0.006`) | >7 (standalone CatBoost: `0.283`, #4) |
| 12 | `Bioavailability_Ma` | 512 / 128 | AUROC ↑ | `0.742 ± 0.006` | Lit. `~0.74–0.77`* | Matches lit. (standalone FusionNet: `0.750`) |

*\*Note: As of December 2026, the live `04bioav` webpage on `tdcommons.ai` displays the `03pgp` table verbatim (`0.942`) due to an upstream HTML template issue.*

---

## Model Parameter Count Breakdown (Median Across 12 TDC Endpoints)

Median `N_train_val` across the 12 canonical TDC endpoints is **849** (median of `728` and `970`).

| Component | Status | Params (1 Fold) | Params (5-Fold CV / 1 Seed) | Notes |
|---|---|---:|---:|---|
| `PRISM-DMPNN` (`hidden=160, depth=3`) | **Trainable** | `520,962` | `2,604,810` | Exact PyTorch `requires_grad` count (`glob_dim=350`) |
| `PRISM-FusionNet` (`hidden=192`, 5 branches) | **Trainable** | `987,654` | `4,938,270` | Exact PyTorch `requires_grad` count |
| `PRISM-MultiKernel` (exact GPU dual fit) | **Trainable** | `850` | `4,250` | Median `N_tr = 849` dual weights $\alpha_i$ + bias |
| GBDT Triad (`CatBoost` + `LightGBM` + `XGBoost`) | **Trainable** | `~52,000` | `~260,000` | Early-stopped leaf/split params (upper bound `882.5k` across 5 folds) |
| `PRISM-Stack` (simplex meta-stacker) | **Trainable** | — | `6` | 6 non-negative simplex weights (5 DoF) |
| **Total Trainable / Tunable Parameters** | **Trainable** | **`~1.56M`** | **`~7.81M`** | **Median trainable parameter count per seed** |
| `DeepChem/ChemBERTa-77M-MLM` (3L, 384d) | **Frozen** | `3,427,440` | `3,427,440` | Static self-supervised feature extractor ("77M" = PubChem corpus size) |

---

## Quickstart: Zero-Trust Independent Verification

Verify all 12 official 5-seed TDC scores directly from the shipped raw predictions (`results/tdc_predictions_5seeds.npz`, 1.6 MB) and SHA-256 manifest (`results/verification_manifest.json`):

```bash
pip install -r requirements.txt
python verify_tdc_admet.py
```

This independently downloads/loads the official `PyTDC` `admet_group`, re-executes `group.evaluate_many(predictions_list)` from scratch, verifies exact agreement (`tol <= 1e-5`) with `results/tdc_admet_results.json`, audits canonical SMILES / InChIKey-14 / Bemis–Murcko scaffold disjointness, and validates SHA-256 digests:
- `results/tdc_admet_results.json`: `d392376d4fe4ec8d9d3992ec49012b112da51a6f08561bfbf9142d281c0b54f1`
- `results/tdc_predictions_5seeds.npz`: `30d4fc9fc15ecab2f1d49c742845a8ebf0a52e10c7c53ec6be00d0d2eb17cb71`

For a lightweight SHA-256 + array-shape/finiteness audit without installing `PyTDC`/`RDKit`:
```bash
python verify_tdc_admet.py --integrity-only
```

---

## Full End-to-End Reproduction

### 1. Reproduce Official 5-Seed TDC ADMET Benchmark Suite
```bash
# Run all 12 canonical TDC endpoints (recommended: 1x NVIDIA GPU with >=16 GB VRAM)
python run_tdc_admet_prism.py --out-dir ./results_repro --tdc-dir ./tdc_data

# Or run a specific subset of endpoints:
python run_tdc_admet_prism.py --out-dir ./results_repro --tdc-dir ./tdc_data solubility_aqsoldb half_life_obach ames
```

### 2. Reproduce In-Silico T1D Beta-Cell Regeneration & Autoimmune Protection Screen
```bash
# Step 1: Fetch 4,214 real experimental bioactivities (DYRK1A, TYK2, JAK1 + 6 clinical refs) from EBI ChEMBL
python fetch_chembl_t1d_targets.py

# Step 2: Run full BW-MOL-PRISM ADMET + PAINS/QED/SA/CNS-MPO lead prioritization
python screen_t1d_leads.py --out-dir ./results_repro --input-csv ./chembl_t1d_bioactivities.csv --tdc-dir ./tdc_data
```

Pre-computed top chemically diverse T1D leads (`IC50 < 100 nM`, PAINS-clean, 1 lead per unique Bemis–Murcko scaffold) and 6 landmark clinical calibration references are included in `results/top_t1d_candidates.csv` and `results/t1d_screen_summary.json`.

---

## Repository Structure

```text
.
├── prism_featurizer.py           # Molecule-intrinsic 2D/3D, 7-FP, and ChemBERTa-77M-MLM featurizer
├── prism_models.py               # PRISM-MultiKernel, PRISM-XTransfer, PRISM-DMPNN, PRISM-FusionNet, GBDTs, PRISM-Stack
├── run_tdc_admet_prism.py        # Official 5-seed TDC ADMET benchmark runner
├── verify_tdc_admet.py           # Zero-trust independent PyTDC verifier & SHA-256 auditor
├── fetch_live_tdc_leaderboard.py # Live tdcommons.ai leaderboard scraper
├── fetch_chembl_t1d_targets.py   # EBI ChEMBL REST API fetcher for DYRK1A, TYK2, JAK1
├── screen_t1d_leads.py           # In-silico T1D lead screening & T1D-PTI prioritization pipeline
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT License
└── results/
    ├── tdc_admet_results.json        # Official 12-endpoint 5-seed results & ablations
    ├── tdc_predictions_5seeds.npz    # Raw 5-seed test predictions (1.6 MB)
    ├── verification_manifest.json    # Independent verification & SHA-256 manifest
    ├── live_tdc_admet_sota.json      # Live tdcommons.ai leaderboard snapshot
    ├── chembl_t1d_fetch_summary.json # ChEMBL bioactivity dataset summary
    ├── top_t1d_candidates.csv        # Top diverse T1D lead scaffolds + 6 clinical references
    └── t1d_screen_summary.json       # Structured T1D screening summary
```

---

## Citation

```bibtex
@misc{coleman2026bwmolprism,
  title  = {BW-MOL-PRISM: Multi-Modal Molecular Kernel--Graph--Language Learning with Zero-Leakage Cross-ADMET Transfer and In-Silico Lead Discovery for Type 1 Diabetes Beta-Cell Regeneration},
  author = {Coleman, Theo},
  year   = {2026},
  note   = {BespokeWorks AI, United Kingdom}
}
```
