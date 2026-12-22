#!/usr/bin/env python3
"""Exploratory 3-segment JT duration editing, tail-translation control, and additive check.

Evaluates PTB-XL exploratory fold 9 healthy candidates across 3 JT subsegments:
  - S1: J point (QRS offset) to T-wave upslope half-maximum (h1)
  - S2: Upslope half-width (h1 to T peak)
  - S3: T peak to T offset
under both post-T-offset tail compression and rigid tail translation (Figure S3, Table S5).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_age_state.beat_extraction import LEADS, T_MS
from ecg_age_state.cohorts import load_ptbxl_metadata, select_ptbxl_edit_candidates
from ecg_age_state.delineation import is_t_wave_eligible, measure_t_line
from ecg_age_state.models import configure_cpu_runtime, load_single_lead_model, predict_single_lead
from ecg_age_state.paths import CACHE_ROOT, OUTPUTS_ROOT, PTBXL_PLUS_ROOT, PTBXL_ROOT, SINGLE_LEAD_MODELS_ROOT
from ecg_age_state.synthetic_editors import InfeasibleEditError, edit_three_segment_jt

NOMINAL_LEVELS = np.array([-45.0, -33.75, -22.5, -11.25, 11.25, 22.5, 33.75, 45.0], dtype=np.float64)
EDIT_ARMS = ("FULL", "S1", "S2", "S3", "NOUP")


def _pooled_origin_slope(dx: np.ndarray, dy: np.ndarray) -> float:
    return float(10.0 * np.sum(dx * dy) / np.sum(dx * dx))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ptbxl-root", type=Path, default=PTBXL_ROOT)
    ap.add_argument("--ptbxl-plus-root", type=Path, default=PTBXL_PLUS_ROOT)
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--models-root", type=Path, default=SINGLE_LEAD_MODELS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "three_segment_edits")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    configure_cpu_runtime(threads=args.threads)
    t0 = time.time()

    df = load_ptbxl_metadata(args.ptbxl_root, folds=(9,))
    info_npz = np.load(args.cache_root / "ptbxl_beats/beats250_info.npz")
    beats_all = np.load(args.cache_root / "ptbxl_beats/beats250.npy", mmap_mode="r")
    id_map = {int(eid): idx for idx, eid in enumerate(info_npz["ecg_id"])}
    pos = np.array([id_map[int(eid)] for eid in df.index])
    beat_info = {k: info_npz[k][pos] for k in ("ok", "rr_ms", "quality")}
    plus = pd.read_csv(args.ptbxl_plus_root / "features/12sl_features.csv", index_col="ecg_id")
    rows, fids = select_ptbxl_edit_candidates(df, beat_info, plus, fold=9, healthy_only=True)
    if args.limit > 0:
        rows, fids = rows[: args.limit], fids[: args.limit]
    beats = np.asarray(beats_all[pos[rows]], dtype=np.float32)

    results: dict[str, object] = {"fold": 9, "nominal_levels_ms": NOMINAL_LEVELS.tolist(), "combos": {}}

    for lead in ("II", "V5"):
        li = LEADS.index(lead)
        b_lead = beats[:, li, :].astype(np.float64)
        valid_idx, seg_lens = [], []
        for i in range(len(b_lead)):
            m = measure_t_line(b_lead[i], fids[i])
            if is_t_wave_eligible(m, fids[i]) and fids[i]["Qoff"] < m["h1"]:
                l1 = m["h1"] - fids[i]["Qoff"]
                l2 = m["tpk"] - m["h1"]
                l3 = fids[i]["Toff"] - m["tpk"]
                valid_idx.append((i, m["h1"], m["tpk"]))
                seg_lens.append((l1, l2, l3, l1 + l2 + l3))
        seg_arr = np.asarray(seg_lens, dtype=np.float64)
        n_v = len(valid_idx)

        for tail_mode in ("compress", "shift"):
            ed = np.zeros((n_v, len(EDIT_ARMS), len(NOMINAL_LEVELS), len(T_MS)), dtype=np.float32)
            ok = np.zeros((n_v, len(EDIT_ARMS), len(NOMINAL_LEVELS)), dtype=bool)
            for k_i, (orig_i, h1, tpk) in enumerate(valid_idx):
                l1, l2, l3, jt = seg_arr[k_i]
                for j, d in enumerate(NOMINAL_LEVELS):
                    s1, s2, s3 = d * l1 / jt, d * l2 / jt, d * l3 / jt
                    plans = {"FULL": (s1, s2, s3), "S1": (s1, 0.0, 0.0), "S2": (0.0, s2, 0.0), "S3": (0.0, 0.0, s3), "NOUP": (s1, 0.0, s3)}
                    for c, arm in enumerate(EDIT_ARMS):
                        try:
                            ed[k_i, c, j] = edit_three_segment_jt(b_lead[orig_i], fids[orig_i], h1, tpk, *plans[arm], tail_mode=tail_mode)
                            ok[k_i, c, j] = True
                        except InfeasibleEditError:
                            pass
            keep = np.where(ok.all(axis=(1, 2)))[0]
            orig_k = np.stack([b_lead[valid_idx[i][0]] for i in keep]).astype(np.float32)
            ed_k = ed[keep]
            seg_k = seg_arr[keep]

            for arch in ("CNN", "ResNet"):
                for pop in ("all", "healthy"):
                    seed_deltas = []
                    for seed in (0, 1, 2):
                        model = load_single_lead_model(arch, f"age_{lead}_{pop}_s{seed}", models_root=args.models_root)
                        p0 = predict_single_lead(model, orig_k)
                        pe = predict_single_lead(model, ed_k.reshape(-1, len(T_MS))).reshape(len(keep), len(EDIT_ARMS), len(NOMINAL_LEVELS))
                        seed_deltas.append(pe - p0[:, None, None])
                    dm = np.mean(seed_deltas, axis=0)  # (n_keep, 5, 8)
                    x_nom = np.broadcast_to(NOMINAL_LEVELS, (len(keep), len(NOMINAL_LEVELS)))
                    jt_col = seg_k[:, 3:4]

                    def _potency(idx_arr):
                        out_p = {}
                        for arm_idx, arm_name, seg_col in ((1, "S1", 0), (2, "S2", 1), (3, "S3", 2)):
                            out_p[arm_name] = _pooled_origin_slope(x_nom[idx_arr] * seg_k[idx_arr, seg_col : seg_col + 1] / jt_col[idx_arr], dm[idx_arr, arm_idx, :])
                        full_s = _pooled_origin_slope(x_nom[idx_arr], dm[idx_arr, 0, :])
                        out_p["FULL"] = full_s
                        out_p["upslope_share"] = _pooled_origin_slope(x_nom[idx_arr], dm[idx_arr, 2, :]) / full_s
                        return out_p

                    est = _potency(np.arange(len(keep)))
                    rng = np.random.default_rng(args.seed)
                    boots = [_potency(rng.integers(0, len(keep), len(keep))) for _ in range(args.n_boot)]
                    ci = {k: [float(np.percentile([b[k] for b in boots], 2.5)), float(np.percentile([b[k] for b in boots], 97.5))] for k in est}
                    key = f"{lead}_{arch}_{pop}_{tail_mode}"
                    results["combos"][key] = {"n": int(len(keep)), "estimate": est, "ci95": ci}

    results["seconds"] = round(time.time() - t0, 2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "three_segment_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved 3-segment JT editing results -> {out_path}")


if __name__ == "__main__":
    main()
