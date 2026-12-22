# Not a Static Clock: Synthetic, Physiological, and Pharmacological Perturbations Reveal State Dependence of AI-ECG Age

Official analysis code, synthetic waveform editing benchmarks, retraining-free counterfactual dissection framework, and figure reproduction suite accompanying the manuscript:

> **Not a Static Clock: Synthetic, Physiological, and Pharmacological Perturbations Reveal State Dependence of Artificial Intelligence-Estimated Electrocardiographic Age**
>
> Wubin Zhang<sup>1</sup>, Mingjie Wang<sup>2</sup>, and Wenjie Cai<sup>1,\*</sup>
>
> <sup>1</sup> School of Health Science and Engineering, University of Shanghai for Science and Technology, Shanghai, China
> <sup>2</sup> School of Basic Medical Sciences, Fudan University, Shanghai, China
> <sup>\*</sup> Correspondence: `wjcai@usst.edu.cn`
>
> Funding: National Natural Science Foundation of China (Grant No. 32271152)

---

## Overview

Artificial intelligence-estimated electrocardiographic (AI-ECG) age is widely investigated as a biomarker of cardiovascular aging, yet it remains unclear how strongly short-term physiological or pharmacological repolarization changes shift predicted ECG age. This repository implements the complete four-stage pipeline reported in the manuscript:

1. **Frozen model benchmark suite (28 networks)**: 24 single-lead median-beat age models (leads II and V5 × 5-block CNN and 17-layer ResNet × all-ECG and healthy-only training × 3 random seeds), 3 lead II interval positive-control CNNs (PR, QRS, QT), and 1 frozen public 12-lead clinical ResNet model ([Lima et al., *Nat Commun* 2021](https://doi.org/10.1038/s41467-021-25351-7), evaluated at the official ×2 voltage scale).
2. **Millisecond-resolution synthetic waveform editors**: Whole-beat and strictly local (`[Ton, Tpk]`) T-wave upslope half-width editing across 12 dose levels (0.50×–1.50×), three-segment repolarization additivity/tail controls, and raw 10-second 12-lead synchronous half-width and uniform JT-stretching editors (±45 ms) with healthy 95% reference-range audits.
3. **In vivo human perturbation analyses**: Drug-free afternoon placebo drift and pharmacological ion-channel challenges in two PhysioNet 5-period crossover trials (ECGRDVQ, *n* = 22; ECGDMMLD, *n* = 22, analyzed under a pre-inference locked protocol) plus acute 20-squat exercise in the USSTDB paired cohort (*n* = 98 pairs).
4. **Retraining-free counterfactual dissection**: Exact raised-cosine (12 ms cosine taper) segment-swap Shapley attribution (3-block exercise; 6-segment drug combination), T-wave internal counterfactual decomposition (pure amplitude scaling, pure temporal shifting, amplitude-matched shape swap), RR-window isolation controls, and fixed-window beat-clamping sensitivity.

---

## Quick Start for Reviewers (< 10 Seconds, No External Downloads)

Lightweight, sanitized aggregate JSON summaries are bundled under [`results/`](results/) (zero raw ECG waveforms and zero participant-level records). **Scope:** the one-command workflow regenerates all 10 manuscript and supplemental figures (including Figure 6D reproduced from the bundled amplitude-matched plotting inputs, or from Stage 05 output via `--beats-npz`) and selected numerical verification checks for Tables 2–4 directly from the bundled aggregate results. The raw-data stage scripts below implement the individual analysis stages; they do not automatically regenerate every frozen aggregate JSON file or Supplemental Tables S1–S10.

### 1. Install environment

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

*(Alternatively, run any script directly without editable install by prefixing `PYTHONPATH=src`.)*

### 2. Reproduce all 10 figures and selected Table 2–4 verification checks

```bash
python scripts/06_figures_and_tables/reproduce_all_figures.py
```

This generates publication-resolution `.pdf` and `.png` outputs (add `--tiff` for LZW-compressed TIFF files: 600 DPI for the Graphic Abstract and main Figures 1–6, and 400 DPI for Supplemental Figures S1–S3) for all 10 figures under `outputs/figures/` (using the bundled amplitude-matched Figure 6D plotting inputs by default), along with figure source data CSVs and `outputs/tables/manuscript_tables_summary.md` (selected verification checks for Tables 2–4).

### 3. Run automated verification tests

```bash
python -m unittest discover -s tests -v
```

The test suite verifies:
- Identity at 1.00× and bit-for-bit preservation of voltages outside `[Ton, Tpk]` for the local upslope editor;
- Raw 10-second editor identity and out-of-window preservation;
- Exact partition of unity (`sum(masks) == 1.0`) and exact Shapley efficiency (`sum(attributions) == f(B) - f(A)`) on nonlinear models;
- Forward-pass tensor shapes for all CNN, single-lead ResNet, and 12-lead `ResNet1d` architectures;
- Repository integrity (no symlinks, no hardcoded local paths, clean Python syntax across all modules and scripts).

---

## Manuscript & Supplemental Figure/Table Mapping

| Manuscript Item | Script | Primary Inputs (`results/` or raw data) |
| --- | --- | --- |
| **Graphic Abstract** | [`scripts/06_figures_and_tables/plot_graphic_abstract.py`](scripts/06_figures_and_tables/plot_graphic_abstract.py) | `results/figure_inputs/fig1_beat_II.npz`, `fig6d_mean_beats.npz`, `results/invivo/invivo_recompute.json`, `results/dissection/*.json` |
| **Figure 1** (Study design & synthetic operator) | [`scripts/06_figures_and_tables/plot_figure1.py`](scripts/06_figures_and_tables/plot_figure1.py) | `results/figure_inputs/fig1_beat_II.npz`, `fig1_beat_II.json` |
| **Figure 2** (Single-lead dose-response & slopes) | [`scripts/06_figures_and_tables/plot_figure2.py`](scripts/06_figures_and_tables/plot_figure2.py) | `results/synthetic/ptbxl_fold10_dose_grid.json`, `chapman_dose_grid.json`, `healthy_reference_percentiles.json` |
| **Figure 3** (Healthy 95% reference-range audit) | [`scripts/06_figures_and_tables/plot_figure3.py`](scripts/06_figures_and_tables/plot_figure3.py) | `results/synthetic/in_distribution_audit.json`, `ptbxl_fold10_dose_grid.json`, `chapman_dose_grid.json` |
| **Figure 4** (Public 12-lead raw 10-s benchmarks) | [`scripts/06_figures_and_tables/plot_figure4.py`](scripts/06_figures_and_tables/plot_figure4.py) | `results/figure_inputs/Figure_4_source_data.csv`, `results/synthetic/lima_*_x2_combined.json`, `lima_jt_own_*.json` |
| **Figure 5** (Placebo drift & USSTDB squat dissection) | [`scripts/06_figures_and_tables/plot_figure5.py`](scripts/06_figures_and_tables/plot_figure5.py) | `results/invivo/invivo_recompute.json`, `usstdb_summary.json`, `results/dissection/segment_swap_results.json`, `mechanism_deepdive.json` |
| **Figure 6** (Dofetilide & late-sodium drug dissection) | [`scripts/06_figures_and_tables/plot_figure6.py`](scripts/06_figures_and_tables/plot_figure6.py) | `results/invivo/invivo_recompute.json`, `results/dissection/segment_swap_results.json`, `mechanism_deepdive.json`, `results/figure_inputs/fig6d_mean_beats.npz` |
| **Figure S1** (Cohort flow diagrams) | [`scripts/06_figures_and_tables/plot_figure_s1.py`](scripts/06_figures_and_tables/plot_figure_s1.py) | `results/synthetic/*`, `results/invivo/ecgdmmld_*_qc.json`, `ecgrdvq_synth_x2.json`, `supplement_tables_extra.json` |
| **Figure S2** (Fold 9, delineation bridge & outside-T restriction) | [`scripts/06_figures_and_tables/plot_figure_s2.py`](scripts/06_figures_and_tables/plot_figure_s2.py) | `results/synthetic/ptbxl_fold9_platform.json`, `ptbxl_fold9_delineation_bridge.json`, `ptbxl_fold10_dose_grid.json`, `chapman_dose_grid.json` |
| **Figure S3** (Three-segment additivity & tail controls) | [`scripts/06_figures_and_tables/plot_figure_s3.py`](scripts/06_figures_and_tables/plot_figure_s3.py) | `results/synthetic/three_segment_additive_check.json` |
| **Selected checks for Tables 2–4** | [`scripts/06_figures_and_tables/build_summary_tables.py`](scripts/06_figures_and_tables/build_summary_tables.py) | `results/synthetic/*`, `results/invivo/*`, `results/dissection/*`, `results/figure_inputs/fig6d_mean_beats.npz` |

---

## Repository Structure

```text
.
├── configs/
│   ├── detector_params.json              # Calibrated median-beat delineator parameters (Supplemental Methods)
│   ├── ecgdmmld_protocol_locked.json     # Pre-inference locked analysis protocol for ECGDMMLD
│   └── paths.example.env                 # Optional environment variable overrides for data/models/cache paths
├── src/ecg_age_state/
│   ├── paths.py                          # Centralized path and checkpoint resolver
│   ├── beat_extraction.py                # 0.5–40 Hz filtering, R-peak alignment, 250 Hz median beats, 400 Hz Lima input
│   ├── delineation.py                    # Calibrated single-lead delineator and T-wave upslope half-width measurement
│   ├── cohorts.py                        # PTB-XL and Chapman cohort metadata & eligibility filters
│   ├── models.py                         # 24 age models, 3 interval control CNNs, Lima 12-lead wrapper, training loop
│   ├── vendor_lima_resnet.py             # ResNet1d architecture from Lima et al. (MIT license; see THIRD_PARTY_LICENSES.md)
│   ├── synthetic_editors.py              # Whole-beat, local, three-segment, and raw 10-s waveform editors
│   ├── dissection.py                     # 12 ms raised-cosine masks, exact Shapley decomposition, T-wave counterfactuals
│   └── stats_utils.py                    # Origin-constrained slopes, Student-t, Holm adjustment, cluster bootstrap, TOST
├── scripts/
│   ├── 01_data_prep/                     # Median-beat extraction and delineator calibration
│   ├── 02_train_models/                  # Training all 24 single-lead age models + 3 positive-control CNNs
│   ├── 03_synthetic_benchmarks/          # Single-lead dose grids, three-segment edits, Lima raw 10-s, ref-range audits
│   ├── 04_invivo_perturbations/          # ECGRDVQ/ECGDMMLD inference, baseline-synthetic edits, stats, USSTDB squats
│   ├── 05_counterfactual_dissection/     # Exact Shapley segment swaps, T-wave counterfactuals, fixed-window sensitivity
│   └── 06_figures_and_tables/            # All 10 figure generators + summary table builder + unified runner
├── results/                              # Sanitized aggregate JSON summaries & anonymized figure inputs (see results/README.md)
├── tests/                                # Automated unit and repository-integrity tests
├── CITATION.cff
├── LICENSE
├── THIRD_PARTY_LICENSES.md
├── pyproject.toml
└── requirements.txt
```

---

## Individual Raw-Data Analysis Stages (Raw Datasets & Pretrained Weights)

The stage scripts below provide the individual analysis stages for users with local copies of the external PhysioNet datasets, pretrained weights, and (where authorized) USSTDB recordings. They do not automatically regenerate every frozen aggregate file in `results/` or Supplemental Tables S1–S10; in particular, `run_lima_raw10s_benchmarks.py` runs per cohort (`fold10` or `chapman`), whereas cross-cohort Holm families reported in Table S6 combine both cohorts' outputs as described in Supplemental Methods. By default, scripts look for datasets in `./data/`, model checkpoints in `./models/`, and intermediate beat caches in `./cache/`. You can point them to any external drive without editing code by exporting the environment variables shown in [`configs/paths.example.env`](configs/paths.example.env):

```bash
export ECG_AGE_DATA_ROOT=/path/to/datasets
export ECG_AGE_MODELS_ROOT=/path/to/models
export ECG_AGE_CACHE_ROOT=/path/to/cache
```

### 1. Public Datasets

Download the five public datasets from PhysioNet and place them under `$ECG_AGE_DATA_ROOT`:

| Dataset | Version / DOI | Expected Subdirectory under `data/` |
| --- | --- | --- |
| **PTB-XL** | v1.0.3 ([`10.13026/kfzx-aw45`](https://doi.org/10.13026/kfzx-aw45)) | `ptbxl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/` |
| **PTB-XL+** | v1.0.1 ([`10.13026/nqnf-jy09`](https://doi.org/10.13026/nqnf-jy09)) | `ptbxl_plus/ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1/` |
| **Chapman-Shaoxing & Ningbo** (`ecg-arrhythmia`) | v1.0.0 ([`10.13026/wgex-er52`](https://doi.org/10.13026/wgex-er52)) | `ecg-arrhythmia/` (plus optional header overrides in `ecg-arrhythmia-wfdb-fixes/`) |
| **ECGRDVQ** | v1.0.0 ([`10.13026/C2HP45`](https://doi.org/10.13026/C2HP45)) | `ecgrdvq/` |
| **ECGDMMLD** | v1.0.0 ([`10.13026/C2D016`](https://doi.org/10.13026/C2D016)) | `ecgdmmld/` |

**USSTDB exercise cohort (restricted access)**: The paired rest-vs-20-squat dataset (*n* = 98 pairs; ethics approval `IRB-AF63-V1.0`) contains human physiological recordings governed by institutional data-use restrictions and is not redistributed publicly. De-identified waveforms and registry files may be requested from the corresponding author (`wjcai@usst.edu.cn`) for academic verification and placed under `data/usstdb/USSTDB/`.

### 2. Frozen Model Weights

- **27 Single-lead checkpoints (`single_lead_models_v1.zip`, 142.8 MB)**:
  - Download `single_lead_models_v1.zip` and `SHA256SUMS.txt` from the GitHub Release assets (SHA256: `88762e2dad9578a16ae07f899842af2ade76879c5fd4e07edff4752a22c004e1`).
  - Unpack into `models/` so checkpoints reside at `models/single_lead/cnn/<run_name>/model.pt` (15 models) and `models/single_lead/resnet/<run_name>/model.pt` (12 models).
  - Alternatively, retrain all 27 checkpoints from scratch on PTB-XL folds 1–8 using Stage 02 below.
- **Public 12-lead clinical model (Lima et al., 2021)**:
  - Download version 1.0.0 from Zenodo ([`10.5281/zenodo.4892365`](https://doi.org/10.5281/zenodo.4892365)) and unpack `model.pth` and `config.json` into `models/lima_age/model/`.
  - Integrity is verified automatically on load against SHA256 `6d649c0323b36fa0d7a33119cd61a049d2bbc24f860205ec8bc48098726ef40b`, and all manuscript analyses evaluate the model with its official `--scale 2.0` voltage factor.

### 3. Stage-by-Stage Execution Commands

```bash
# Stage 01: Extract 250 Hz median beats and verify delineator calibration
python scripts/01_data_prep/prepare_ptbxl_beats.py
python scripts/01_data_prep/calibrate_delineator.py
python scripts/01_data_prep/prepare_chapman_beats.py

# Stage 02 (optional if downloading pretrained bundle): Train all 27 single-lead models
python scripts/02_train_models/train_single_lead_models.py --all

# Stage 03: Synthetic benchmarks (single-lead dose grids, 3-segment additivity, Lima raw 10-s)
python scripts/03_synthetic_benchmarks/run_single_lead_dose_grid.py --cohort fold9
python scripts/03_synthetic_benchmarks/run_single_lead_dose_grid.py --cohort fold10
python scripts/03_synthetic_benchmarks/run_single_lead_dose_grid.py --cohort chapman
python scripts/03_synthetic_benchmarks/run_three_segment_edits.py
python scripts/03_synthetic_benchmarks/run_lima_raw10s_benchmarks.py --cohort fold10 --mode halfwidth --scale 2.0
python scripts/03_synthetic_benchmarks/run_lima_raw10s_benchmarks.py --cohort chapman --mode halfwidth --scale 2.0
python scripts/03_synthetic_benchmarks/run_lima_raw10s_benchmarks.py --cohort fold10 --mode jt --scale 2.0
python scripts/03_synthetic_benchmarks/run_lima_raw10s_benchmarks.py --cohort chapman --mode jt --scale 2.0

# Stage 04: In vivo drug trials (ECGRDVQ, ECGDMMLD) and acute squats (USSTDB)
python scripts/04_invivo_perturbations/run_drug_trial_inference.py --trial ecgrdvq --scale 2.0
python scripts/04_invivo_perturbations/run_drug_baseline_synthetic.py --trial ecgrdvq --scale 2.0
python scripts/04_invivo_perturbations/run_drug_trial_stats.py --trial ecgrdvq \
    --pred-csv outputs/invivo/ecgrdvq/ecgrdvq_predictions.csv \
    --synth-csv outputs/invivo/ecgrdvq/baseline_edit_predictions.csv

python scripts/04_invivo_perturbations/run_drug_trial_inference.py --trial ecgdmmld --scale 2.0
python scripts/04_invivo_perturbations/run_drug_baseline_synthetic.py --trial ecgdmmld --scale 2.0
python scripts/04_invivo_perturbations/run_drug_trial_stats.py --trial ecgdmmld \
    --pred-csv outputs/invivo/ecgdmmld/ecgdmmld_predictions.csv \
    --synth-csv outputs/invivo/ecgdmmld/baseline_edit_predictions.csv

# Requires authorized local copy of USSTDB under $ECG_AGE_DATA_ROOT/usstdb/USSTDB
python scripts/04_invivo_perturbations/run_usstdb_exercise.py

# Stage 05: Counterfactual dissection (exact Shapley, T-wave counterfactuals + amplitude-matched Figure 6D NPZ, fixed-window sensitivity)
python scripts/05_counterfactual_dissection/run_segment_swap_shapley.py
python scripts/05_counterfactual_dissection/run_twave_counterfactuals.py
python scripts/05_counterfactual_dissection/run_fixed_window_sensitivity.py

# Stage 06: Reproduce all 10 figures and selected Table 2–4 checks from bundled aggregate results
python scripts/06_figures_and_tables/reproduce_all_figures.py
# Or explicitly pass the Stage 05 amplitude-matched Figure 6D NPZ into plot_figure6.py:
python scripts/06_figures_and_tables/plot_figure6.py --beats-npz outputs/dissection/fig6d_mean_beats.npz
```

---

## Citation & License

- **Code license**: Released under the [MIT License](LICENSE).
- **Third-party code**: `src/ecg_age_state/vendor_lima_resnet.py` incorporates the `ResNet1d` architecture from Lima et al. (*Nat Commun* 2021), originally distributed under the MIT License; see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
- **Citation**: See [`CITATION.cff`](CITATION.cff).
