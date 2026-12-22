#!/usr/bin/env python3
"""Public 12-lead clinical model (Lima et al., official x2 voltage scale) synthetic benchmarks
on raw 10-second 500 Hz ECGs (PTB-XL fold 10 & Chapman).

Runs beat-by-beat synchronous 12-lead editing preserving RR intervals, P-QRS complexes, and
Einthoven's law:
  1. Upslope half-width editing across 12 nonzero levels (0.50x-1.50x) + 1.00x neutral control
  2. Uniform full-JT stretching across 9 levels (-45 to +45 ms) with >= 20 ms TP feasibility guard

Outputs per-cohort summary statistics (Table 2, Figure 4, Table S6) and per-record arrays for
healthy 95% reference-range sensitivity audits.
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
    detect_r_anchors_500hz,
    extract_median_beat_250,
    read_wfdb_12lead_mv,
    to_lima_input,
)
from ecg_age_state.cohorts import is_chapman_healthy_sinus, load_ptbxl_metadata, select_ptbxl_edit_candidates
from ecg_age_state.delineation import FIDUCIAL_KEYS, fiducials_eligible, is_t_wave_eligible, measure_t_line
from ecg_age_state.models import configure_cpu_runtime, load_lima_12lead_model, predict_lima_12lead
from ecg_age_state.paths import (
    CACHE_ROOT,
    CHAPMAN_FIXES_ROOT,
    CHAPMAN_ROOT,
    LIMA_MODEL_DIR,
    OUTPUTS_ROOT,
    PTBXL_PLUS_ROOT,
    PTBXL_ROOT,
)
from ecg_age_state.stats_utils import holm_adjust, origin_slope_per_10ms, student_t_summary
from ecg_age_state.synthetic_editors import (
    HALFWIDTH_GRID_12,
    HALFWIDTH_PRIMARY_8,
    JT_GRID_9,
    JT_PRIMARY_4,
    InfeasibleEditError,
    edit_halfwidth_whole_beat,
    edit_raw10s_halfwidth,
    edit_raw10s_jt,
    is_raw10s_jt_feasible,
    plan_raw10s_jt_beats,
)


def _resolve_chapman_path(record: str, rel_path: str, chapman_root: Path, fixes_root: Path) -> Path:
    base = fixes_root if record in ("JS01052", "JS23074") else chapman_root
    if "/WFDBRecords/" in rel_path:
        return base / "WFDBRecords" / rel_path.split("/WFDBRecords/", 1)[1]
    return Path(rel_path)


def run_benchmark(
    cohort: str,
    mode: str,
    anchor_lead: str,
    ptbxl_root: Path,
    ptbxl_plus_root: Path,
    chapman_root: Path,
    chapman_fixes_root: Path,
    cache_root: Path,
    lima_dir: Path,
    scale: float,
    limit: int,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    net = load_lima_12lead_model(lima_dir, verify_sha256=True)
    li = LEADS.index(anchor_lead)

    if cohort == "fold10":
        df = load_ptbxl_metadata(ptbxl_root, folds=(10,))
        info_npz = np.load(cache_root / "ptbxl_beats/beats250_info.npz")
        beats_all = np.load(cache_root / "ptbxl_beats/beats250.npy", mmap_mode="r")
        id_map = {int(eid): idx for idx, eid in enumerate(info_npz["ecg_id"])}
        pos = np.array([id_map[int(eid)] for eid in df.index])
        beat_info = {k: info_npz[k][pos] for k in ("ok", "rr_ms", "quality")}
        plus = pd.read_csv(ptbxl_plus_root / "features/12sl_features.csv", index_col="ecg_id")
        rows, fids = select_ptbxl_edit_candidates(df, beat_info, plus, fold=10, healthy_only=True)
        rec_paths = [ptbxl_root / df["filename_hr"].iloc[r] for r in rows]
        rec_ids = df.index.to_numpy()[rows]
        beats = np.asarray(beats_all[pos[rows]], dtype=np.float32)
    else:
        meta = pd.read_csv(cache_root / "chapman_beats/chapman_meta.csv")
        beats_all = np.load(cache_root / "chapman_beats/chapman_beats250.npy", mmap_mode="r")
        det_offset = 0.0507354736328125
        rows_list, fids, rec_paths, rec_ids_list = [], [], [], []
        for idx, row in meta.iterrows():
            if not (bool(row["ok"]) and not bool(row["bad_lead"])):
                continue
            if not (18.0 <= float(row["age"]) <= 89.0 and is_chapman_healthy_sinus(row["dx"])):
                continue
            f = {k: float(row[k]) for k in FIDUCIAL_KEYS}
            if fiducials_eligible(f, float(row["rr_ms"]), float(row["R_amp_II"]) + det_offset):
                rows_list.append(int(idx))
                fids.append(f)
                rec_paths.append(_resolve_chapman_path(str(row["record"]), str(row["rel_path"]), chapman_root, chapman_fixes_root))
                rec_ids_list.append(str(row["record"]))
        rows = np.asarray(rows_list, dtype=int)
        rec_ids = np.asarray(rec_ids_list)
        beats = np.asarray(beats_all[rows], dtype=np.float32)

    if limit > 0:
        rec_paths, rec_ids, beats, fids = rec_paths[:limit], rec_ids[:limit], beats[:limit], fids[:limit]

    if mode == "halfwidth":
        levels = HALFWIDTH_GRID_12 + [1.0]
        dpred_rows, dx_rows, kept_ids, beats_edited = [], [], [], []
        for idx_r, (rpath, rid, b12, f) in enumerate(zip(rec_paths, rec_ids, beats, fids)):
            y_ref = b12[li].astype(np.float64)
            m0 = measure_t_line(y_ref, f)
            if not is_t_wave_eligible(m0, f):
                continue
            base_hw = m0["tpk"] - m0["h1"]
            try:
                sig, fs, _ = read_wfdb_12lead_mv(rpath)
                _, anchors_500 = detect_r_anchors_500hz(sig)
                anchors_ms = np.asarray(anchors_500, dtype=np.float64) * 2.0
                xs = [to_lima_input(sig, fs)]
                dx_rec = []
                n_ed = 0
                for w in levels:
                    ed_sig, n_e = edit_raw10s_halfwidth(sig, anchors_ms, f, m0, w, fs=fs)
                    xs.append(to_lima_input(ed_sig, fs))
                    if w != 1.0:
                        yw = edit_halfwidth_whole_beat(y_ref, f, m0, w, side="up")
                        mw = measure_t_line(yw, f, sign=m0["sign"])
                        dx_rec.append((mw["tpk"] - mw["h1"]) - base_hw)
                        n_ed = n_e
                preds = predict_lima_12lead(net, np.stack(xs), scale=scale)
                dpred_rows.append(preds[1:] - preds[0])
                dx_rows.append(dx_rec)
                kept_ids.append(rid)
                beats_edited.append(n_ed)
            except (InfeasibleEditError, ValueError):
                continue

        dp = np.asarray(dpred_rows, dtype=np.float64)
        dx = np.asarray(dx_rows, dtype=np.float64)
        prim_idx = [HALFWIDTH_GRID_12.index(w) for w in HALFWIDTH_PRIMARY_8]
        slopes = origin_slope_per_10ms(dx[:, prim_idx], dp[:, prim_idx])
        summary = {
            "cohort": cohort,
            "mode": "halfwidth",
            "anchor_lead": anchor_lead,
            "scale": scale,
            "n_evaluated": int(len(dp)),
            "median_beats_edited": float(np.median(beats_edited)) if beats_edited else 0.0,
            "neutral_max_abs_diff_years": float(np.max(np.abs(dp[:, -1]))) if len(dp) else 0.0,
            "primary_slope": student_t_summary(slopes),
        }
        return summary, {"record_id": np.asarray(kept_ids), "dx_ms": dx, "dpred": dp}

    # mode == "jt"
    dpred_rows, feas_rows, kept_ids = [], [], []
    for rpath, rid, f in zip(rec_paths, rec_ids, fids):
        try:
            sig, fs, _ = read_wfdb_12lead_mv(rpath)
            _, anchors_500 = detect_r_anchors_500hz(sig)
            anchors_ms = np.asarray(anchors_500, dtype=np.float64) * 2.0
            plan, _ = plan_raw10s_jt_beats(anchors_ms, f)
            feas = [is_raw10s_jt_feasible(plan, f, d) for d in JT_GRID_9]
            xs = [to_lima_input(sig, fs)]
            for d, ok_d in zip(JT_GRID_9, feas):
                ed_sig = edit_raw10s_jt(sig, plan, f, d, fs=fs) if ok_d else sig
                xs.append(to_lima_input(ed_sig, fs))
            preds = predict_lima_12lead(net, np.stack(xs), scale=scale)
            dp_rec = preds[1:] - preds[0]
            dp_rec[~np.asarray(feas, dtype=bool)] = np.nan
            dpred_rows.append(dp_rec)
            feas_rows.append(feas)
            kept_ids.append(rid)
        except (InfeasibleEditError, ValueError):
            continue

    dp = np.asarray(dpred_rows, dtype=np.float64)
    feas_arr = np.asarray(feas_rows, dtype=bool)
    p4_idx = [JT_GRID_9.index(d) for d in JT_PRIMARY_4]
    ok_p4 = feas_arr[:, p4_idx].all(axis=1)
    dx_p4 = np.broadcast_to(np.asarray(JT_PRIMARY_4), (int(ok_p4.sum()), len(JT_PRIMARY_4)))
    slopes = origin_slope_per_10ms(dx_p4, dp[ok_p4][:, p4_idx]) if ok_p4.any() else np.zeros(0)
    summary = {
        "cohort": cohort,
        "mode": "uniform_jt",
        "anchor_lead": anchor_lead,
        "scale": scale,
        "n_total": int(len(dp)),
        "n_primary_feasible": int(ok_p4.sum()),
        "primary_slope": student_t_summary(slopes),
    }
    return summary, {"record_id": np.asarray(kept_ids), "dpred": dp, "feasible": feas_arr}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", choices=("fold10", "chapman"), required=True)
    ap.add_argument("--mode", choices=("halfwidth", "jt"), required=True)
    ap.add_argument("--anchor-lead", choices=("II", "V5"), default="II")
    ap.add_argument("--scale", type=float, default=2.0, help="Official Lima voltage scale factor (default 2.0).")
    ap.add_argument("--ptbxl-root", type=Path, default=PTBXL_ROOT)
    ap.add_argument("--ptbxl-plus-root", type=Path, default=PTBXL_PLUS_ROOT)
    ap.add_argument("--chapman-root", type=Path, default=CHAPMAN_ROOT)
    ap.add_argument("--chapman-fixes-root", type=Path, default=CHAPMAN_FIXES_ROOT)
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--lima-dir", type=Path, default=LIMA_MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "lima_raw10s")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    configure_cpu_runtime(threads=args.threads)
    t0 = time.time()
    summary, arrays = run_benchmark(
        args.cohort,
        args.mode,
        args.anchor_lead,
        args.ptbxl_root,
        args.ptbxl_plus_root,
        args.chapman_root,
        args.chapman_fixes_root,
        args.cache_root,
        args.lima_dir,
        args.scale,
        args.limit,
    )
    summary["seconds"] = round(time.time() - t0, 2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"lima_{args.mode}_{args.cohort}_{args.anchor_lead}_x{args.scale:g}"
    (args.out_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.out_dir / f"{stem}_arrays.npz", **arrays)
    print(f"Completed {stem}: primary slope = {summary['primary_slope'].get('mean', float('nan')):.2f} y/10ms")


if __name__ == "__main__":
    main()
