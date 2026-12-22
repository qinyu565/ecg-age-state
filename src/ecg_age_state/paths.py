"""Centralized, environment-configurable paths for datasets, weights, caches, and results.

All paths resolve relative to the repository root by default and can be overridden via
environment variables (`ECG_AGE_DATA_ROOT`, `ECG_AGE_MODELS_ROOT`, `ECG_AGE_CACHE_ROOT`,
`ECG_AGE_RESULTS_ROOT`, `ECG_AGE_OUTPUTS_ROOT`) so reviewers can mount datasets anywhere
on disk without editing code.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_path(env_name: str, default: Path) -> Path:
    val = os.environ.get(env_name)
    return Path(val).expanduser().resolve() if val else default


DATA_ROOT = _env_path("ECG_AGE_DATA_ROOT", REPO_ROOT / "data")
MODELS_ROOT = _env_path("ECG_AGE_MODELS_ROOT", REPO_ROOT / "models")
CACHE_ROOT = _env_path("ECG_AGE_CACHE_ROOT", REPO_ROOT / "cache")
RESULTS_ROOT = _env_path("ECG_AGE_RESULTS_ROOT", REPO_ROOT / "results")
OUTPUTS_ROOT = _env_path("ECG_AGE_OUTPUTS_ROOT", REPO_ROOT / "outputs")
CONFIGS_ROOT = REPO_ROOT / "configs"

# Public PhysioNet dataset default locations
PTBXL_ROOT = DATA_ROOT / "ptbxl" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
PTBXL_PLUS_ROOT = DATA_ROOT / "ptbxl_plus" / "ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1"
CHAPMAN_ROOT = DATA_ROOT / "ecg-arrhythmia"
CHAPMAN_FIXES_ROOT = DATA_ROOT / "ecg-arrhythmia-wfdb-fixes"
ECGRDVQ_ROOT = DATA_ROOT / "ecgrdvq"
ECGDMMLD_ROOT = DATA_ROOT / "ecgdmmld"

# Restricted exercise cohort (not bundled; available upon request under DUA)
USSTDB_ROOT = DATA_ROOT / "usstdb" / "USSTDB"

# Model checkpoint locations
SINGLE_LEAD_MODELS_ROOT = MODELS_ROOT / "single_lead"
LIMA_MODEL_DIR = MODELS_ROOT / "lima_age" / "model"

LIMA_WEIGHTS_SHA256 = "6d649c0323b36fa0d7a33119cd61a049d2bbc24f860205ec8bc48098726ef40b"


def resolve_single_lead_checkpoint(arch: str, run_name: str, models_root: Path | None = None) -> Path:
    """Return path to a single-lead CNN or ResNet checkpoint `model.pt`.

    Supports both the clean release layout (`models/single_lead/<cnn|resnet>/<run_name>/model.pt`)
    and the original training output layout (`ecg_age_singlebeat_v1/runs/...`).
    """
    base = Path(models_root) if models_root is not None else SINGLE_LEAD_MODELS_ROOT
    arch_norm = arch.strip().lower()
    if arch_norm not in ("cnn", "resnet"):
        raise ValueError(f"Unsupported architecture '{arch}'; expected 'CNN' or 'ResNet'.")

    candidates = [
        base / arch_norm / run_name / "model.pt",
        base / ("ecg_age_singlebeat_v1" if arch_norm == "cnn" else "ecg_age_resnet_singlebeat_v1") / "runs" / run_name / "model.pt",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Checkpoint not found for {arch}/{run_name}. Checked: "
        + ", ".join(str(c) for c in candidates)
        + ". Download the pretrained model bundle from GitHub Releases or train via scripts/02_train_models/."
    )
