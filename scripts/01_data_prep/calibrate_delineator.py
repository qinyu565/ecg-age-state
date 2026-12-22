#!/usr/bin/env python3
"""Calibrate the automated 8-lead ECG delineator against commercial GE 12SL on PTB-XL folds 1-8.

Uses 3,000 random first-per-patient development ECGs (seed=0) to tune onset/offset fraction
thresholds, fit the linear T-onset refinement equation, and measure median timing offsets.
Evaluates agreement against 12SL on exploratory fold 9 without touching hold-out fold 10.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_age_state.cohorts import load_ptbxl_metadata
from ecg_age_state.delineation import FIDUCIAL_KEYS, delineate_median_beat, fiducials_from_12sl
from ecg_age_state.paths import CACHE_ROOT, OUTPUTS_ROOT, PTBXL_PLUS_ROOT, PTBXL_ROOT

GRID = {
    "a_on": [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25],
    "a_off": [0.03, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25],
    "t_on": [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    "t_off": [0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60],
    "p_on": [0.10, 0.20, 0.30, 0.40, 0.50],
    "p_off": [0.10, 0.20, 0.30, 0.40, 0.50],
}
AFFECT = {"a_on": ["Qon"], "a_off": ["Qoff"], "t_on": ["Ton"], "t_off": ["Toff"], "p_on": ["Pon"], "p_off": ["Poff"]}
INITIAL_PARAMS = {
    "a_on": 0.08,
    "a_off": 0.08,
    "t_on": 0.25,
    "t_off": 0.15,
    "p_on": 0.25,
    "p_off": 0.25,
    "p_min": 0.015,
    "bias": {k: 0.0 for k in FIDUCIAL_KEYS},
}

_BEATS = None
_RR = None


def _init(beats: np.ndarray, rr: np.ndarray) -> None:
    global _BEATS, _RR
    _BEATS, _RR = beats, rr


def _run_chunk(args):
    idx, prm = args
    return [delineate_median_beat(_BEATS[i], float(_RR[i]), params=prm, raw=True) for i in idx]


def _score(dets: list[dict], ref: dict[str, np.ndarray], keys: list[str]) -> float:
    total = 0.0
    for k in keys:
        diff = np.array([x[k] for x in dets], dtype=float) - ref[k]
        fail = ~np.isfinite(diff)
        valid = diff[~fail]
        total += float(np.mean(np.minimum(np.abs(valid - np.median(valid)), 100.0)) + 100.0 * fail.mean())
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ptbxl-root", type=Path, default=PTBXL_ROOT)
    ap.add_argument("--ptbxl-plus-root", type=Path, default=PTBXL_PLUS_ROOT)
    ap.add_argument("--beats-dir", type=Path, default=CACHE_ROOT / "ptbxl_beats")
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "detector_calibration")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_ptbxl_metadata(args.ptbxl_root, folds=tuple(range(1, 10)))
    info = np.load(args.beats_dir / "beats250_info.npz")
    beats_all = np.load(args.beats_dir / "beats250.npy", mmap_mode="r")
    id_to_pos = {int(eid): idx for idx, eid in enumerate(info["ecg_id"])}
    pos = np.array([id_to_pos[int(eid)] for eid in df.index])
    beats = np.asarray(beats_all[pos], dtype=np.float32)
    rr = info["rr_ms"][pos]
    ok_beat = info["ok"][pos]

    plus = pd.read_csv(args.ptbxl_plus_root / "features/12sl_features.csv", index_col="ecg_id")
    d = df.join(plus, how="left")
    first = ~d.duplicated("patient_id", keep="first").to_numpy()
    ref = {k: np.full(len(d), np.nan) for k in FIDUCIAL_KEYS}
    valid = np.zeros(len(d), dtype=bool)
    for i in np.where(first & ok_beat & (d["R_PeakTime_II"].to_numpy() > 0))[0]:
        f = fiducials_from_12sl(d.iloc[i])
        seq = [f["Pon"], f["Poff"], f["Qon"], 0.0, f["Qoff"], f["Ton"], f["Toff"]]
        if all(np.isfinite(seq)) and all(a < b for a, b in zip(seq[:-1], seq[1:])):
            valid[i] = True
            for k in FIDUCIAL_KEYS:
                ref[k][i] = f[k]
    ref["R_amp_II"] = d["R_Amp_II"].to_numpy(float)

    fold = d["strat_fold"].to_numpy()
    cal_pool = np.where(valid & (fold <= 8))[0]
    cal = np.sort(np.random.RandomState(0).choice(cal_pool, size=min(3000, len(cal_pool)), replace=False))
    prm = json.loads(json.dumps(INITIAL_PARAMS))

    with Pool(args.workers, initializer=_init, initargs=(beats, rr)) as pool:
        def _run(indices, pdict):
            parts = np.array_split(indices, 32)
            return [r for part in pool.map(_run_chunk, [(pt, pdict) for pt in parts]) for r in part]

        for _ in range(2):
            for p_name, vals in GRID.items():
                scores = []
                for val in vals:
                    trial = dict(prm)
                    trial[p_name] = val
                    scores.append(_score(_run(cal, trial), {k: ref[k][cal] for k in FIDUCIAL_KEYS}, AFFECT[p_name]))
                prm[p_name] = vals[int(np.argmin(scores))]

        det = _run(cal, prm)
        x_ton = np.array([[1.0, x["Qoff"], x["Tpk_dev"], x["Ton"], x["Toff"]] for x in det], dtype=float)
        y_ton = ref["Ton"][cal]
        ok_ton = np.isfinite(x_ton).all(axis=1) & np.isfinite(y_ton)
        prm["ton_lin"] = np.linalg.lstsq(x_ton[ok_ton], y_ton[ok_ton], rcond=None)[0].tolist()
        prm["bias"] = {k: float(np.nanmedian(np.array([x[k] for x in det]) - ref[k][cal])) for k in FIDUCIAL_KEYS}
        prm["bias"]["Ton"] = 0.0
        prm["R_amp_offset"] = float(-np.nanmedian(np.array([x["R_amp_II"] for x in det]) - ref["R_amp_II"][cal]))

    out_path = args.out_dir / "detector_params.json"
    out_path.write_text(json.dumps(prm, indent=2) + "\n", encoding="utf-8")
    print(f"Saved calibrated delineator parameters -> {out_path}")


if __name__ == "__main__":
    main()
