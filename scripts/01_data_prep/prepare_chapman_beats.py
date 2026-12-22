#!/usr/bin/env python3
"""Prepare 250 Hz RR-isolated median beats and calibrated fiducials for Chapman-Shaoxing/Ningbo.

Applies the identical median-beat pipeline used on PTB-XL plus the calibrated automated
delineator (`configs/detector_params.json`) across all 45,152 recordings in PhysioNet
`ecg-arrhythmia` v1.0.0.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_age_state.beat_extraction import LEADS, extract_median_beat_250, read_wfdb_12lead_mv
from ecg_age_state.cohorts import read_chapman_wfdb_header
from ecg_age_state.delineation import CALIBRATED_DETECTOR_PARAMS, FIDUCIAL_KEYS, delineate_median_beat
from ecg_age_state.paths import CACHE_ROOT, CHAPMAN_ROOT, CONFIGS_ROOT

_PARAMS = CALIBRATED_DETECTOR_PARAMS


def _init_worker(params: dict) -> None:
    global _PARAMS
    _PARAMS = params


def _process_one(hea_str: str):
    import wfdb

    rec_path, age, sex, dx = read_chapman_wfdb_header(hea_str)
    rec = {
        "record": Path(rec_path).name,
        "rel_path": str(Path(rec_path)),
        "age": age,
        "sex": sex,
        "dx": ",".join(sorted(dx)),
        "err": "",
        "bad_lead": False,
    }
    try:
        hdr = wfdb.rdheader(rec_path)
        if hdr.fs != 500 or hdr.sig_len != 5000 or [s.upper() for s in hdr.sig_name] != [l.upper() for l in LEADS]:
            rec["err"] = f"header fs={hdr.fs} len={hdr.sig_len}"
            return rec, None
        sig, fs, _ = read_wfdb_12lead_mv(rec_path)
        rec["bad_lead"] = bool(np.isnan(sig).any() or (np.nanmax(sig, axis=1) - np.nanmin(sig, axis=1) < 0.05).any())
        iso, nb, rr, qual = extract_median_beat_250(sig, fs)
        if iso is None:
            rec["err"] = "fewer_than_3_beats"
            return rec, None
        beat_f16 = iso.astype(np.float16)
        rec.update(n_beats=int(nb), rr_ms=float(rr), quality=float(qual))
        det = delineate_median_beat(beat_f16.astype(np.float32), rr, params=_PARAMS)
        rec.update({k: det[k] for k in FIDUCIAL_KEYS + ["R_amp_II", "p_peak", "Tpk_dev"]})
        return rec, beat_f16
    except Exception as exc:  # pragma: no cover
        rec["err"] = repr(exc)[:200]
        return rec, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chapman-root", type=Path, default=CHAPMAN_ROOT)
    ap.add_argument("--detector-params", type=Path, default=CONFIGS_ROOT / "detector_params.json")
    ap.add_argument("--out-dir", type=Path, default=CACHE_ROOT / "chapman_beats")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    params = json.loads(args.detector_params.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    heas = sorted(str(p) for p in (args.chapman_root / "WFDBRecords").rglob("*.hea"))
    if args.limit > 0:
        heas = heas[: args.limit]

    t0 = time.time()
    with Pool(args.workers, initializer=_init_worker, initargs=(params,)) as pool:
        results = pool.map(_process_one, heas, chunksize=64)

    meta = pd.DataFrame([r for r, _ in results])
    beats = np.zeros((len(results), 12, 250), dtype=np.float16)
    ok = np.zeros(len(results), dtype=bool)
    for i, (_, b) in enumerate(results):
        if b is not None:
            beats[i] = b
            ok[i] = True
    meta["ok"] = ok
    np.save(args.out_dir / "chapman_beats250.npy", beats)
    meta.to_csv(args.out_dir / "chapman_meta.csv", index=False)
    print(
        f"Prepared Chapman median beats: {ok.sum()}/{len(results)} valid in {time.time() - t0:.1f} s "
        f"(bad_lead={int(meta['bad_lead'].sum())}) -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
