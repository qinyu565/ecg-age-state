#!/usr/bin/env python3
"""USSTDB acute 20-squat exercise evaluation (Lead II frozen models + positive controls).

Note: USSTDB raw recordings are restricted under institutional ethics approval and are NOT
bundled in this repository. Once authorized recordings are placed under `USSTDB_ROOT`, this
script extracts 250 Hz Lead II median beats for the 98 rest/post-squat pairs, runs the 12
frozen Lead II age models (4 model groups) and 3 interval positive-control CNNs, and computes
training-population stratification, sex stratification (Welch t test), and 5-predictor paired
multivariable OLS regression (Table 3, Figure 5C, Table S8 Panels A-B).
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ecg_age_state.beat_extraction import (
    extract_usstdb_lead2_median,
    pair_usstdb_chronological,
    parse_usstdb_sections,
    read_usstdb_w_file,
    read_xlsx_sheet1_rows,
)
from ecg_age_state.delineation import measure_single_lead_t
from ecg_age_state.models import (
    POSITIVE_CONTROL_NAMES,
    configure_cpu_runtime,
    load_lead_model_groups,
    predict_lead_ensemble,
)
from ecg_age_state.paths import OUTPUTS_ROOT, SINGLE_LEAD_MODELS_ROOT, USSTDB_ROOT
from ecg_age_state.stats_utils import bootstrap_mean_ci

II_GROUPS = ["II_CNN_all", "II_CNN_healthy", "II_ResNet_all", "II_ResNet_healthy"]


def load_usstdb_pairs(usstdb_dir: Path) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Load USSTDB registry spreadsheet and build Lead II raw & RR-isolated 250 Hz median beats."""
    db_xlsx = usstdb_dir / "usst_db.xlsx"
    if not db_xlsx.is_file():
        db_xlsx = next(p for p in sorted(usstdb_dir.glob("*.xlsx")) if "peak" not in p.name.lower())
    rows = read_xlsx_sheet1_rows(db_xlsx)
    header = rows[0][:4]
    body = [r[:4] + [""] * (4 - len(r[:4])) for r in rows[1:] if any(x != "" for x in r[:4])]
    reg = pd.DataFrame(body, columns=header)

    # Optional auxiliary registry (e.g., sex column if stored in usst_db2.xlsx)
    db2_xlsx = usstdb_dir / "usst_db2.xlsx"
    if db2_xlsx.is_file() and "sex" not in reg.columns:
        rows2 = read_xlsx_sheet1_rows(db2_xlsx)
        if len(rows2) > 1 and "bed_number" in rows2[0] and "sex" in rows2[0]:
            reg2 = pd.DataFrame(rows2[1:], columns=rows2[0])[["bed_number", "sex"]].drop_duplicates("bed_number")
            reg = reg.merge(reg2, on="bed_number", how="left")

    # Map (row_idx, seg_idx) -> local R-peak indices from usst_R_peaks.xlsx when available
    rpeak_map: dict[int, dict[int, list[int]]] = {}
    pk_xlsx = usstdb_dir / "usst_R_peaks.xlsx"
    if pk_xlsx.is_file():
        for r in read_xlsx_sheet1_rows(pk_xlsx):
            if len(r) < 2 or not r[0].strip():
                continue
            parts = [p.strip() for p in r[0].split(",")]
            if len(parts) != 2:
                continue
            ri, si = int(parts[0]), int(parts[1])
            peaks = [int(x.strip()) for x in r[1].split(",") if x.strip().isdigit()]
            rpeak_map.setdefault(ri, {})[si] = peaks

    data_dir = usstdb_dir / "sData" if (usstdb_dir / "sData").is_dir() else (usstdb_dir / "ECG_Data")
    rpeak_txt_dir = usstdb_dir / "Rpeaks"

    by_file: dict[str, dict[str, object]] = {}
    for row_idx, row in reg.iterrows():
        fname = str(row.get("ecg_data_file", "")).strip()
        if not fname:
            continue
        wpath = data_dir / fname
        if not wpath.is_file():
            continue
        sections = parse_usstdb_sections(row.get("available section", ""))
        if not sections:
            continue
        rpeaks: dict[int, list[int]] | list[list[int]] | None = rpeak_map.get(int(row_idx))
        if rpeaks is None and rpeak_txt_dir.is_dir():
            rp_path = rpeak_txt_dir / (Path(fname).stem + ".txt")
            if rp_path.is_file():
                rpeaks = [ast.literal_eval(ln.strip()) for ln in rp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ii_500, _ = read_usstdb_w_file(wpath)
        iso, raw_med, nb, rr_ms, qual = extract_usstdb_lead2_median(
            ii_500, sections, rpeaks, rpeaks_are_local=True
        )
        if iso is not None:
            by_file[fname] = {"iso": iso, "med250": raw_med, "n_beats": nb, "rr_ms": rr_ms, "qual": qual}

    return reg, by_file


def _paired_ols_5pred(df_p: pd.DataFrame, y_col: str) -> dict[str, object]:
    sub = df_p.dropna(subset=["d_hr", "d_ctrl_JT_ms", "d_II_t_amp", "d_II_s2_ms", "d_pred_ctrl_PR_Int_Global_II", y_col])
    X = np.column_stack(
        [
            np.ones(len(sub)),
            sub["d_hr"].to_numpy() / 10.0,
            sub["d_ctrl_JT_ms"].to_numpy() / 10.0,
            -sub["d_II_t_amp"].to_numpy() / 0.1,
            sub["d_II_s2_ms"].to_numpy() / 10.0,
            sub["d_pred_ctrl_PR_Int_Global_II"].to_numpy() / 10.0,
        ]
    )
    y = sub[y_col].to_numpy(dtype=float)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df_res = len(y) - X.shape[1]
    s2 = float(np.sum(resid**2) / df_res)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_res)
    t_crit = float(stats.t.ppf(0.975, df=df_res))
    r2 = float(1.0 - np.sum(resid**2) / np.sum((y - y.mean()) ** 2))
    names = ["intercept", "hr_per_10bpm", "jt_per_10ms", "t_amp_per_0p1mV_drop", "halfwidth_per_10ms", "pr_per_10ms"]
    return {
        "n": int(len(sub)),
        "df_residual": int(df_res),
        "r2": r2,
        "predictors": {
            nm: {"coef": float(beta[i]), "ci95": [float(beta[i] - t_crit * se[i]), float(beta[i] + t_crit * se[i])], "t": float(t_vals[i]), "p": float(p_vals[i])}
            for i, nm in enumerate(names)
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--usstdb-dir", type=Path, default=USSTDB_ROOT)
    ap.add_argument("--models-root", type=Path, default=SINGLE_LEAD_MODELS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "invivo/usstdb")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    configure_cpu_runtime(threads=args.threads)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    reg, by_file = load_usstdb_pairs(args.usstdb_dir)
    groups_ii, ctrls_ii = load_lead_model_groups("II", models_root=args.models_root, include_controls=True)

    fnames = sorted(by_file.keys())
    x_iso = np.stack([by_file[f]["iso"] for f in fnames], axis=0)
    preds = predict_lead_ensemble(x_iso, groups_ii, ctrls_ii)

    rec_rows = []
    for idx, fname in enumerate(fnames):
        qrs_v = float(preds["ctrl_QRS_Dur_Global_II"][idx])
        qt_v = float(preds["ctrl_QT_Int_Global_II"][idx])
        jt_v = qt_v - qrs_v
        tm = measure_single_lead_t(by_file[fname]["iso"], qrs_v, jt_v)
        row_out = {
            "file": fname,
            "rr_ms": by_file[fname]["rr_ms"],
            "hr": 60000.0 / by_file[fname]["rr_ms"],
            "ctrl_JT_ms": jt_v,
            "pred_II_SB_mean": float(preds["II_four"][idx]),
            "pred_II_all2": float(preds["II_all2"][idx]),
            "pred_II_healthy2": float(preds["II_healthy2"][idx]),
            "II_t_amp": tm["t_amp"],
            "II_s2_ms": tm["s2_ms"],
        }
        for g in II_GROUPS:
            row_out[f"pred_{g}"] = float(preds[g][idx])
        for c in POSITIVE_CONTROL_NAMES:
            row_out[f"pred_{c}"] = float(preds[c][idx])
        rec_rows.append(row_out)

    rec_df = pd.DataFrame(rec_rows).set_index("file")
    # Pair resting (pre) and post-squat (post) recordings chronologically per participant
    pair_rows = []
    for pinfo in pair_usstdb_chronological(reg, set(rec_df.index)):
        pre_f, post_f = pinfo["pre_file"], pinfo["post_file"]
        pr = {"sex": pinfo["sex"]}
        for col in rec_df.columns:
            pr[f"d_{col}"] = float(rec_df.loc[post_f, col] - rec_df.loc[pre_f, col])
        pair_rows.append(pr)

    paired = pd.DataFrame(pair_rows)
    summary = {
        "n_pairs": int(len(paired)),
        "overall_4model": bootstrap_mean_ci(paired["d_pred_II_SB_mean"]),
        "all_ecg_models": bootstrap_mean_ci(paired["d_pred_II_all2"]),
        "healthy_only_models": bootstrap_mean_ci(paired["d_pred_II_healthy2"]),
        "all_minus_healthy": bootstrap_mean_ci(paired["d_pred_II_all2"] - paired["d_pred_II_healthy2"]),
        "physiology": {
            "d_hr": bootstrap_mean_ci(paired["d_hr"]),
            "d_rr_ms": bootstrap_mean_ci(paired["d_rr_ms"]),
            "d_jt_ms": bootstrap_mean_ci(paired["d_ctrl_JT_ms"]),
            "d_t_amp_mV": bootstrap_mean_ci(paired["d_II_t_amp"]),
            "d_halfwidth_ms": bootstrap_mean_ci(paired["d_II_s2_ms"]),
        },
        "multivariable_ols_4model": _paired_ols_5pred(paired, "d_pred_II_SB_mean"),
        "multivariable_ols_all": _paired_ols_5pred(paired, "d_pred_II_all2"),
        "multivariable_ols_healthy": _paired_ols_5pred(paired, "d_pred_II_healthy2"),
        "seconds": round(time.time() - t0, 2),
    }

    # Note: Do NOT publish participant IDs or filenames in public repositories.
    out_json = args.out_dir / "usstdb_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[USSTDB] n={len(paired)} pairs | 4-model shift = {summary['overall_4model']['mean']:+.2f} y -> {out_json}")


if __name__ == "__main__":
    main()
