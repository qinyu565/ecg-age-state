#!/usr/bin/env python3
"""Healthy 95% reference-range sensitivity audit (Figure 3, Table 2, Table S4 Panel E).

Computes cohort- and lead-specific 2.5th-97.5th percentile limits (both absolute and
covariate-adjusted conditional residuals) on unedited healthy ECGs, filters out individual
edited levels falling outside healthy limits, and refits through-the-origin slopes for units
retaining >= 2 in-range editing levels (plus >= 20 ms TP feasibility for uniform JT edits).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_age_state.paths import OUTPUTS_ROOT
from ecg_age_state.stats_utils import origin_slope_per_10ms


def refit_in_range_slopes(
    baseline_val: np.ndarray,
    covariates: np.ndarray,
    dx_matrix: np.ndarray,
    dpred_matrix: np.ndarray,
    extra_feasible_mask: np.ndarray | None = None,
    min_levels: int = 2,
) -> dict[str, object]:
    """Filter per-level edits against absolute & conditional healthy 95% bounds and refit slopes."""
    abs_lo, abs_hi = np.percentile(baseline_val, [2.5, 97.5])
    design = np.column_stack([np.ones(len(baseline_val)), covariates])
    beta = np.linalg.lstsq(design, baseline_val, rcond=None)[0]
    expected = design @ beta
    resid0 = baseline_val - expected
    res_lo, res_hi = np.percentile(resid0, [2.5, 97.5])

    edited_val = baseline_val[:, None] + dx_matrix
    edited_res = edited_val - expected[:, None]
    in_abs = (edited_val >= abs_lo) & (edited_val <= abs_hi)
    in_res = (edited_res >= res_lo) & (edited_res <= res_hi)
    keep = in_abs & in_res & np.isfinite(dx_matrix) & np.isfinite(dpred_matrix)
    if extra_feasible_mask is not None:
        keep &= extra_feasible_mask.astype(bool)

    slopes = []
    for i in range(len(baseline_val)):
        m = keep[i]
        if int(m.sum()) >= min_levels and np.sum(dx_matrix[i, m] ** 2) > 0:
            slopes.append(float(origin_slope_per_10ms(dx_matrix[i, m], dpred_matrix[i, m])))
    s_arr = np.asarray(slopes, dtype=np.float64)
    mean = float(s_arr.mean()) if len(s_arr) else float("nan")
    se = float(s_arr.std(ddof=1) / np.sqrt(len(s_arr))) if len(s_arr) > 1 else float("nan")
    return {
        "abs_95_limits": [float(abs_lo), float(abs_hi)],
        "resid_95_limits": [float(res_lo), float(res_hi)],
        "pct_outside_abs_by_level": (100.0 * (1.0 - in_abs.mean(axis=0))).tolist(),
        "pct_outside_both_by_level": (100.0 * (1.0 - (in_abs & in_res).mean(axis=0))).tolist(),
        "n_refitted": int(len(s_arr)),
        "mean_slope": mean,
        "ci95_normal": [mean - 1.96 * se, mean + 1.96 * se],
        "frac_positive": float(np.mean(s_arr > 0.0)) if len(s_arr) else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-csv", type=Path, required=True, help="CSV with baseline feature and covariates.")
    ap.add_argument("--feature-col", required=True, help="Baseline feature column (e.g., upslope_halfwidth_ms or jt_ms).")
    ap.add_argument("--covar-cols", nargs="+", required=True, help="Covariate columns for conditional residual model.")
    ap.add_argument("--arrays-npz", type=Path, required=True, help="NPZ containing dx_ms, dpred (and optional feasible).")
    ap.add_argument("--out-json", type=Path, default=OUTPUTS_ROOT / "reference_range_audit.json")
    args = ap.parse_args()

    df = pd.read_csv(args.baseline_csv)
    z = np.load(args.arrays_npz)
    base = df[args.feature_col].to_numpy(dtype=np.float64)
    cov = df[args.covar_cols].to_numpy(dtype=np.float64)
    feas = z["feasible"] if "feasible" in z.files else None
    out = refit_in_range_slopes(base, cov, z["dx_ms"], z["dpred"], extra_feasible_mask=feas)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Refitted in-range slope: {out['mean_slope']:.2f} y/10ms (n={out['n_refitted']})")


if __name__ == "__main__":
    main()
