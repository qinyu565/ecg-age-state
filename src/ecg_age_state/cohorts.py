"""Cohort metadata loaders and eligibility filters for PTB-XL and Chapman-Shaoxing/Ningbo."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from .beat_extraction import beat_limits
from .delineation import fiducials_eligible, fiducials_from_12sl

SNOMED_SINUS_RHYTHM = "426783006"
SNOMED_SINUS_CODES = {"426783006", "426177001", "427084000", "427393009"}


def load_ptbxl_metadata(ptbxl_root: Path, folds: tuple[int, ...] = tuple(range(1, 11))) -> pd.DataFrame:
    """Load PTB-XL v1.0.3 metadata filtered to adults aged 18-89 years without pacemakers."""
    df = pd.read_csv(ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")
    df = df[df["strat_fold"].isin(folds)]
    df = df[(df["age"] >= 18) & (df["age"] <= 89)]
    if "pacemaker" in df.columns:
        df = df[df["pacemaker"].isna()]
    scp = pd.read_csv(ptbxl_root / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]

    def _superclasses(codes_str: str) -> list[str]:
        d = ast.literal_eval(codes_str)
        return sorted({str(scp.loc[c, "diagnostic_class"]) for c in d if c in scp.index})

    df["superclasses"] = df["scp_codes"].apply(_superclasses)
    df["healthy"] = df["superclasses"].apply(lambda s: s == ["NORM"])
    return df


def select_ptbxl_edit_candidates(
    df: pd.DataFrame,
    beat_info: dict[str, np.ndarray],
    plus_12sl: pd.DataFrame,
    fold: int,
    healthy_only: bool = True,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Select first eligible record per participant in `fold` passing 12SL geometric checks."""
    joined = df.join(plus_12sl, how="left")
    keep = (joined["strat_fold"].to_numpy() == fold) & beat_info["ok"].astype(bool)
    if healthy_only:
        keep &= joined["healthy"].to_numpy(dtype=bool)
    first_per_patient = ~joined.duplicated("patient_id", keep="first").to_numpy()
    keep &= first_per_patient & (joined["R_PeakTime_II"].to_numpy() > 0)

    rows: list[int] = []
    fids: list[dict[str, float]] = []
    for idx in np.where(keep)[0]:
        row = joined.iloc[idx]
        f = fiducials_from_12sl(row)
        rr = float(beat_info["rr_ms"][idx])
        r_amp = float(row["R_Amp_II"]) if pd.notna(row["R_Amp_II"]) else float("nan")
        if fiducials_eligible(f, rr, r_amp):
            rows.append(int(idx))
            fids.append(f)
    return np.asarray(rows, dtype=int), fids


def read_chapman_wfdb_header(hea_path: str | Path) -> tuple[str, float, str | None, set[str]]:
    """Parse age, sex, and SNOMED-CT diagnosis codes from a Chapman/Ningbo `.hea` file."""
    age = float("nan")
    sex: str | None = None
    dx: set[str] = set()
    for line in Path(hea_path).read_text(errors="replace").splitlines():
        if line.startswith("#Age:"):
            try:
                age = float(line.split(":", 1)[1].strip())
            except ValueError:
                age = float("nan")
        elif line.startswith("#Sex:"):
            sex = line.split(":", 1)[1].strip()
        elif line.startswith("#Dx:"):
            dx = {c.strip() for c in line.split(":", 1)[1].split(",") if c.strip()}
    return str(Path(hea_path).with_suffix("")), age, sex, dx


def is_chapman_healthy_sinus(dx_str: str) -> bool:
    """Isolated normal sinus rhythm (SNOMED-CT 426783006 only)."""
    codes = {c.strip() for c in str(dx_str).split(",") if c.strip()}
    return codes == {SNOMED_SINUS_RHYTHM}
