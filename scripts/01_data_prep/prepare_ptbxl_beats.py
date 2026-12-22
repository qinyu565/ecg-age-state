#!/usr/bin/env python3
"""Prepare 250 Hz RR-isolated 12-lead median beats for PTB-XL (folds 1-10).

Reads raw 500 Hz WFDB recordings from PTB-XL v1.0.3, applies 0.5-40 Hz 2nd-order
Butterworth filtering, +/-8 mV clipping, 12-lead R-peak detection aligned to Lead II,
pointwise median beat extraction (-400 to +596 ms at 250 Hz), and RR-based isolation
([-0.45*RR, +0.60*RR]).

Outputs (under CACHE_ROOT/ptbxl_beats/):
  - beats250.npy       float16 array (N, 12, 250)
  - beats250_info.npz  ecg_id, ok, n_beats, rr_ms, quality
  - prep_log.json      summary counts and runtime
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ecg_age_state.beat_extraction import T_MS, extract_median_beat_250, read_wfdb_12lead_mv
from ecg_age_state.cohorts import load_ptbxl_metadata
from ecg_age_state.paths import CACHE_ROOT, PTBXL_ROOT


def _process_one(path_str: str):
    try:
        sig, fs, _ = read_wfdb_12lead_mv(path_str)
        if abs(fs - 500.0) > 1e-6 or sig.shape != (12, 5000):
            return f"Unexpected shape/fs: {sig.shape} @ {fs} Hz"
        return extract_median_beat_250(sig, fs)
    except Exception as exc:  # pragma: no cover - logged per record
        return repr(exc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ptbxl-root", type=Path, default=PTBXL_ROOT)
    ap.add_argument("--out-dir", type=Path, default=CACHE_ROOT / "ptbxl_beats")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Optional record cap for smoke tests.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_ptbxl_metadata(args.ptbxl_root, folds=tuple(range(1, 11)))
    if args.limit > 0:
        df = df.iloc[: args.limit]
    paths = [str(args.ptbxl_root / rel) for rel in df["filename_hr"]]

    t0 = time.time()
    with Pool(args.workers) as pool:
        results = pool.map(_process_one, paths, chunksize=64)

    n = len(df)
    beats = np.zeros((n, 12, len(T_MS)), dtype=np.float16)
    ok = np.zeros(n, dtype=bool)
    n_beats = np.zeros(n, dtype=np.int32)
    rr_ms = np.full(n, np.nan, dtype=np.float64)
    quality = np.full(n, np.nan, dtype=np.float64)
    errors = []

    for i, item in enumerate(results):
        if isinstance(item, tuple) and item[0] is not None:
            iso, nb, rr, qual = item
            beats[i] = iso.astype(np.float16)
            ok[i] = True
            n_beats[i] = nb
            rr_ms[i] = rr
            quality[i] = qual
        elif isinstance(item, str):
            errors.append((int(df.index[i]), item))

    np.save(args.out_dir / "beats250.npy", beats)
    np.savez(
        args.out_dir / "beats250_info.npz",
        ecg_id=df.index.to_numpy(),
        ok=ok,
        n_beats=n_beats,
        rr_ms=rr_ms,
        quality=quality,
    )
    log = {
        "n_records": n,
        "n_ok": int(ok.sum()),
        "n_errors": len(errors),
        "sample_errors": errors[:20],
        "seconds": round(time.time() - t0, 2),
    }
    (args.out_dir / "prep_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared PTB-XL median beats: {ok.sum()}/{n} valid in {log['seconds']} s -> {args.out_dir}")


if __name__ == "__main__":
    main()
