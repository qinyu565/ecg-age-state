#!/usr/bin/env python3
"""19-condition baseline synthetic edits on -0.5 h drug-trial ECGs (ECGRDVQ & ECGDMMLD).

Applies 19 controlled synthetic conditions per qualified -0.5 h baseline ECG:
  - Unedited baseline (base)
  - 5 uniform JT levels: -45, -22.5, +22.5, +45, +78 ms
  - Combined +78 ms JT + 0.7x T-wave amplitude (JTT)
  - 3 T-wave amplitude levels: 0.6x, 0.8x, 1.2x
  - 4 PR levels: -20, -10, +10, +20 ms
  - 5 RR levels: -150, -75, +75, +150, +225 ms

Evaluates the public 12-lead Lima model (official x2 scale) and 24 single-lead models to
produce matched participant-level synthetic JT expectations without extrapolation (Table 4,
Figure 6A-B, Table S9).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from ecg_age_state.beat_extraction import (
    LEADS,
    detect_r_anchors_500hz,
    extract_median_beat_250,
    read_wfdb_12lead_mv,
    to_lima_input,
)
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
from ecg_age_state.synthetic_editors import (
    DRUG_BASELINE_EDITS,
    InfeasibleEditError,
    edit_raw10s_jt,
    edit_raw10s_pr,
    edit_raw10s_rr,
    edit_raw10s_tamp,
    is_raw10s_jt_feasible,
    plan_raw10s_jt_beats,
)


def _locate_trial_files(trial: str, data_dir: Path) -> tuple[Path, Path, str]:
    csv_name = "SCR-002.Clinical.Data.csv" if trial == "ecgrdvq" else "SCR-003.Clinical.Data.csv"
    arm_col = "EXTRT" if trial == "ecgrdvq" else "TRTA"
    raw_root = next((c for c in [data_dir / "raw"] + sorted(data_dir.glob("*/raw")) if c.is_dir()), None)
    csv_path = next((c for c in [data_dir / csv_name] + sorted(data_dir.glob(f"*/{csv_name}")) if c.is_file()), None)
    if raw_root is None or csv_path is None:
        raise FileNotFoundError(f"Could not find {trial} raw/ and {csv_name} under {data_dir}.")
    return raw_root, csv_path, arm_col


def _estimate_fiducials_1000hz(sig_1000: np.ndarray, row: pd.Series) -> tuple[np.ndarray, dict[str, float] | None]:
    sig_500 = resample_poly(sig_1000, 1, 2, axis=1)
    x500, anchors_500 = detect_r_anchors_500hz(sig_500)
    anchors_ms = np.asarray(anchors_500, dtype=np.float64) * 2.0
    if len(anchors_ms) < 4:
        return anchors_ms, None
    rr = np.diff(anchors_ms)
    if not ((rr >= 0.70 * np.median(rr)) & (rr <= 1.30 * np.median(rr))).all():
        return anchors_ms, None

    beats = [x500[:, a - 200 : a + 300] for a in anchors_500 if a - 200 >= 0 and a + 300 <= x500.shape[1]]
    if len(beats) < 3:
        return anchors_ms, None
    med = np.median(np.stack(beats, axis=0), axis=0)
    t500 = np.arange(-400.0, 600.0, 2.0)

    qrs, pr, qt = float(row["QRS"]), float(row["PR"]), float(row["QT"])
    if not (np.isfinite(qrs) and np.isfinite(pr) and np.isfinite(qt)):
        return anchors_ms, None

    sv = np.sqrt(((np.diff(med, axis=1) / 2.0) ** 2).sum(axis=0))
    n_q = int(round(qrs / 2.0))
    best_sc, qon = -np.inf, float("nan")
    for s in np.arange(-90.0, -10.0 + 1.0, 2.0):
        if s + qrs < 10.0:
            continue
        k = int(round((s - t500[0]) / 2.0))
        sc = float(sv[k : k + n_q].sum())
        if sc > best_sc:
            best_sc, qon = sc, float(s)

    f = {"Qon": qon, "Pon": qon - pr, "Qoff": qon + qrs, "Toff": qon + qt}
    y_ii = med[1]
    base_v = float(np.mean(np.interp(np.arange(f["Pon"] - 10.0, f["Pon"] + 0.1, 2.0), t500, y_ii)))
    ts = np.arange(f["Pon"], qon - 4.0 + 0.1, 2.0)
    poff = float("nan")
    if len(ts) >= 3:
        dev = np.interp(ts, t500, y_ii) - base_v
        ip = int(np.argmax(np.abs(dev)))
        after = np.flatnonzero(np.abs(dev[ip:]) <= 0.15 * abs(dev[ip]))
        poff = float(ts[ip + after[0]]) if len(after) else 0.5 * (float(ts[ip]) + qon)
        poff = float(np.round(min(poff, qon - 2.0)))
    f["Poff"] = poff
    f["Ton"] = f["Qoff"] + 0.5 * (f["Toff"] - f["Qoff"])

    seq = [f["Pon"], f["Poff"], f["Qon"], 0.0, f["Qoff"], f["Toff"]]
    if not (all(np.isfinite(seq)) and all(a < b for a, b in zip(seq[:-1], seq[1:]))):
        return anchors_ms, None
    if f["Toff"] - f["Qoff"] < 150.0 or f["Pon"] < -390.0:
        return anchors_ms, None
    return anchors_ms, f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trial", choices=("ecgrdvq", "ecgdmmld"), required=True)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--lima-dir", type=Path, default=LIMA_MODEL_DIR)
    ap.add_argument("--models-root", type=Path, default=SINGLE_LEAD_MODELS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    configure_cpu_runtime(threads=args.threads)
    data_dir = args.data_dir or (ECGRDVQ_ROOT if args.trial == "ecgrdvq" else ECGDMMLD_ROOT)
    out_dir = args.out_dir or (OUTPUTS_ROOT / "invivo" / args.trial)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_root, csv_path, arm_col = _locate_trial_files(args.trial, data_dir)
    df = pd.read_csv(csv_path)
    base_df = df[df["TPT"] == -0.5].copy().reset_index(drop=True)
    if args.smoke:
        base_df = base_df.iloc[:6].copy()

    t0 = time.time()
    net_lima = load_lima_12lead_model(args.lima_dir, verify_sha256=True)
    groups_ii, ctrls_ii = load_lead_model_groups("II", models_root=args.models_root, include_controls=True)
    groups_v5, _ = load_lead_model_groups("V5", models_root=args.models_root, include_controls=False)

    li_ii, li_v5 = LEADS.index("II"), LEADS.index("V5")
    records = []
    n_qual, n_slots, n_feasible = 0, 0, 0

    for _, row in base_df.iterrows():
        rec_path = raw_root / str(int(row["RANDID"])) / str(row["EGREFID"])
        sig, fs, _ = read_wfdb_12lead_mv(rec_path)
        anchors_ms, f = _estimate_fiducials_1000hz(sig, row)
        if f is None:
            continue
        n_qual += 1
        plan_jt, _ = plan_raw10s_jt_beats(anchors_ms, f, t_start=0.0, t_end=(sig.shape[1] - 1) * (1000.0 / fs))

        lima_batch, ii_batch, v5_batch, meta_batch = [], [], [], []
        for kind, val in DRUG_BASELINE_EDITS:
            n_slots += 1
            try:
                if kind == "base":
                    ed = sig
                elif kind == "JT":
                    if not is_raw10s_jt_feasible(plan_jt, f, val):
                        raise InfeasibleEditError("TP gap < 20 ms")
                    ed = edit_raw10s_jt(sig, plan_jt, f, val, fs=fs)
                elif kind == "JTT":
                    if not is_raw10s_jt_feasible(plan_jt, f, val):
                        raise InfeasibleEditError("TP gap < 20 ms")
                    ed = edit_raw10s_jt(sig, plan_jt, f, val, fs=fs)
                    f_jtt = dict(f, Toff=f["Toff"] + val)
                    ed = edit_raw10s_tamp(ed, anchors_ms, f_jtt, scale=0.7, fs=fs)
                elif kind == "TAMP":
                    ed = edit_raw10s_tamp(sig, anchors_ms, f, scale=val, fs=fs)
                elif kind == "PR":
                    ed = edit_raw10s_pr(sig, anchors_ms, f, delta_pr_ms=val, fs=fs)
                elif kind == "RR":
                    ed = edit_raw10s_rr(sig, anchors_ms, f, delta_rr_ms=val, fs=fs)
                else:
                    continue
                iso, _, _, _ = extract_median_beat_250(ed, fs)
                if iso is None:
                    raise InfeasibleEditError("median beat failed")
                lima_batch.append(to_lima_input(ed, fs))
                ii_batch.append(iso[li_ii])
                v5_batch.append(iso[li_v5])
                meta_batch.append({"RANDID": int(row["RANDID"]), "EGREFID": str(row["EGREFID"]), "ARM": str(row[arm_col]), "kind": kind, "dose": float(val)})
                n_feasible += 1
            except (InfeasibleEditError, ValueError):
                continue

        if not meta_batch:
            continue
        p_lima = predict_lima_12lead(net_lima, np.stack(lima_batch), scale=args.scale)
        p_ii = predict_lead_ensemble(np.stack(ii_batch), groups_ii, ctrls_ii)
        p_v5 = predict_lead_ensemble(np.stack(v5_batch), groups_v5, None)
        for j, mrow in enumerate(meta_batch):
            mrow["pred_Lima"] = float(p_lima[j])
            for g in SINGLE_LEAD_GROUPS:
                mrow[f"pred_{g}"] = float(p_ii[g][j] if g.startswith("II_") else p_v5[g][j])
            mrow["pred_SB8"] = float(np.mean([mrow[f"pred_{g}"] for g in SINGLE_LEAD_GROUPS]))
            for cname in POSITIVE_CONTROL_NAMES:
                mrow[f"pred_{cname}"] = float(p_ii[cname][j])
            records.append(mrow)

    out_csv = out_dir / "baseline_edit_predictions.csv"
    pd.DataFrame(records).to_csv(out_csv, index=False)
    qc = {
        "trial": args.trial,
        "n_baseline_total": int(len(base_df)),
        "n_qualified": int(n_qual),
        "n_slots": int(n_slots),
        "n_feasible": int(n_feasible),
        "seconds": round(time.time() - t0, 2),
    }
    (out_dir / "synth_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.trial}] Baseline synthetic edits: {n_feasible}/{n_slots} feasible across {n_qual} qualified baselines -> {out_csv}")


if __name__ == "__main__":
    main()
