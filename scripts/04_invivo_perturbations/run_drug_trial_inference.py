#!/usr/bin/env python3
"""Frozen-model inference across FDA 5-period crossover trials (ECGRDVQ & ECGDMMLD).

Evaluates all 28 frozen models without retraining:
  - Public 12-lead clinical ResNet1d (Lima et al., official x2 voltage scale, SHA256 verified)
  - 24 single-lead median-beat age models (8 three-seed groups -> SB8 mean)
  - 3 Lead II interval positive-control CNNs (PR, QRS, QT)
  - Independent single-lead T-wave morphology measures (amplitude, peak time, upslope half-width)

Usage:
  python scripts/04_invivo_perturbations/run_drug_trial_inference.py --trial ecgrdvq
  python scripts/04_invivo_perturbations/run_drug_trial_inference.py --trial ecgdmmld
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_age_state.beat_extraction import (
    LEADS,
    T_MS,
    extract_median_beat_250,
    read_wfdb_12lead_mv,
    to_lima_input,
)
from ecg_age_state.delineation import measure_single_lead_t
from ecg_age_state.models import (
    POSITIVE_CONTROL_NAMES,
    SINGLE_LEAD_GROUPS,
    configure_cpu_runtime,
    load_lead_model_groups,
    load_lima_12lead_model,
    predict_lead_ensemble,
    predict_lima_12lead,
)
from ecg_age_state.paths import (
    ECGDMMLD_ROOT,
    ECGRDVQ_ROOT,
    LIMA_MODEL_DIR,
    OUTPUTS_ROOT,
    SINGLE_LEAD_MODELS_ROOT,
)


def _locate_trial_files(trial: str, data_dir: Path) -> tuple[Path, Path, str]:
    csv_name = "SCR-002.Clinical.Data.csv" if trial == "ecgrdvq" else "SCR-003.Clinical.Data.csv"
    arm_col = "EXTRT" if trial == "ecgrdvq" else "TRTA"
    raw_root = next((c for c in [data_dir / "raw"] + sorted(data_dir.glob("*/raw")) if c.is_dir()), None)
    csv_path = next((c for c in [data_dir / csv_name] + sorted(data_dir.glob(f"*/{csv_name}")) if c.is_file()), None)
    if raw_root is None or csv_path is None:
        raise FileNotFoundError(f"Could not find {trial} raw/ directory and {csv_name} under {data_dir}.")
    return raw_root, csv_path, arm_col


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trial", choices=("ecgrdvq", "ecgdmmld"), required=True)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--lima-dir", type=Path, default=LIMA_MODEL_DIR)
    ap.add_argument("--models-root", type=Path, default=SINGLE_LEAD_MODELS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--scale", type=float, default=2.0, help="Official Lima voltage scale factor.")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="Restrict to first 2 participants for a smoke test.")
    args = ap.parse_args()

    configure_cpu_runtime(threads=args.threads)
    data_dir = args.data_dir or (ECGRDVQ_ROOT if args.trial == "ecgrdvq" else ECGDMMLD_ROOT)
    out_dir = args.out_dir or (OUTPUTS_ROOT / "invivo" / args.trial)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_root, csv_path, arm_col = _locate_trial_files(args.trial, data_dir)
    df = pd.read_csv(csv_path)
    bad_pr = (df["PR"] < 0) | (df["PR"] > 1000)
    if bad_pr.any():
        df.loc[bad_pr, "PR"] = np.nan
    df["JT"] = df["QT"] - df["QRS"]

    if args.smoke:
        keep_ids = sorted(df["RANDID"].unique())[:2]
        df = df[df["RANDID"].isin(keep_ids)].copy().reset_index(drop=True)

    t0 = time.time()
    net_lima = load_lima_12lead_model(args.lima_dir, verify_sha256=True)
    groups_ii, ctrls_ii = load_lead_model_groups("II", models_root=args.models_root, include_controls=True)
    groups_v5, _ = load_lead_model_groups("V5", models_root=args.models_root, include_controls=False)

    n = len(df)
    lima_inputs = []
    beats_ii = np.zeros((n, 1, len(T_MS)), dtype=np.float32)
    beats_v5 = np.zeros((n, 1, len(T_MS)), dtype=np.float32)
    beat_ok = np.zeros(n, dtype=bool)
    n_beats_arr = np.zeros(n, dtype=np.int32)
    rr_med_arr = np.full(n, np.nan)
    qual_arr = np.full(n, np.nan)

    morph_cols = [f"{ld}_{m}" for ld in ("II", "V5") for m in ("t_amp", "tpk_ms", "s2_ms", "fwhm_ms", "t_foot_tan", "st_flat_tan", "t_foot_10")]
    morph_data = {c: np.full(n, np.nan) for c in morph_cols}
    li_ii, li_v5 = LEADS.index("II"), LEADS.index("V5")

    for i, row in df.iterrows():
        rec_path = raw_root / str(int(row["RANDID"])) / str(row["EGREFID"])
        sig, fs, _ = read_wfdb_12lead_mv(rec_path)
        lima_inputs.append(to_lima_input(sig, fs))
        iso, nb, rr, qual = extract_median_beat_250(sig, fs)
        n_beats_arr[i] = nb
        if iso is not None:
            beat_ok[i] = True
            rr_med_arr[i] = rr
            qual_arr[i] = qual
            beats_ii[i, 0] = iso[li_ii]
            beats_v5[i, 0] = iso[li_v5]
            qrs_v, jt_v = float(row["QRS"]), float(row["JT"])
            for ld_name, b1d in (("II", iso[li_ii]), ("V5", iso[li_v5])):
                tm = measure_single_lead_t(b1d, qrs_v, jt_v)
                for mk, mv in tm.items():
                    morph_data[f"{ld_name}_{mk}"][i] = mv

    df["pred_Lima"] = predict_lima_12lead(net_lima, np.stack(lima_inputs), scale=args.scale)
    df["beat_ok"] = beat_ok
    df["n_beats"] = n_beats_arr
    df["rr_med_ms"] = rr_med_arr
    df["beat_qual"] = qual_arr
    for c, arr in morph_data.items():
        df[c] = arr

    valid = np.where(beat_ok)[0]
    preds_ii = predict_lead_ensemble(beats_ii[valid], groups_ii, ctrls_ii)
    preds_v5 = predict_lead_ensemble(beats_v5[valid], groups_v5, None)
    for g in SINGLE_LEAD_GROUPS:
        col = f"pred_{g}"
        df[col] = np.nan
        src = preds_ii[g] if g.startswith("II_") else preds_v5[g]
        df.loc[valid, col] = src
    for cname in POSITIVE_CONTROL_NAMES:
        col = f"pred_{cname}"
        df[col] = np.nan
        df.loc[valid, col] = preds_ii[cname]
    df["pred_SB8"] = df[[f"pred_{g}" for g in SINGLE_LEAD_GROUPS]].mean(axis=1)

    pred_csv = out_dir / f"{args.trial}_predictions.csv"
    df.to_csv(pred_csv, index=False)
    qc = {
        "trial": args.trial,
        "n_ecgs": int(n),
        "n_participants": int(df["RANDID"].nunique()),
        "beat_ok": int(beat_ok.sum()),
        "lima_scale": args.scale,
        "bad_pr_cleaned": int(bad_pr.sum()),
        "seconds": round(time.time() - t0, 2),
    }
    (out_dir / "infer_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.trial}] Completed inference on {n} ECGs ({beat_ok.sum()} valid beats) in {qc['seconds']} s -> {pred_csv}")


if __name__ == "__main__":
    main()
