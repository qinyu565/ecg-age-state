#!/usr/bin/env python3
"""12-level T-wave upslope half-width synthetic dose-response across 24 single-lead models.

Runs both whole-beat PCHIP editing and dose-matched local cubic-easing editing across all
12 nonzero levels (0.50x to 1.50x) plus the 1.00x neutral identity control on PTB-XL
(fold 9 exploratory or fold 10 validation) or Chapman external validation.

Computes:
  - Waveform quality audits (peak drift <= 0.01 mV, peak shift <= 1 ms, outside-T <= 0.01 mV,
    monotone half-width progression, neutral 1.00x identity)
  - Primary through-the-origin slopes across 0.70-1.30x (years/10 ms) with two-sided Student-t
    95% CIs and Holm correction (Table 2, Figure 2, Table S3)
  - Central 4-level (0.90-1.10x) slopes and curve-shape contrasts (flattening and asymmetry)
  - Uniform full-JT stretching reference slopes (+/-11.25, +/-22.5 ms) for single-lead models
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_age_state.beat_extraction import LEADS, T_MS
from ecg_age_state.cohorts import is_chapman_healthy_sinus, load_ptbxl_metadata, select_ptbxl_edit_candidates
from ecg_age_state.delineation import FIDUCIAL_KEYS, fiducials_eligible, is_t_wave_eligible, measure_t_line
from ecg_age_state.models import configure_cpu_runtime, load_single_lead_model, predict_single_lead
from ecg_age_state.paths import CACHE_ROOT, OUTPUTS_ROOT, PTBXL_PLUS_ROOT, PTBXL_ROOT, SINGLE_LEAD_MODELS_ROOT
from ecg_age_state.stats_utils import holm_adjust, origin_slope_per_10ms, student_t_summary
from ecg_age_state.synthetic_editors import (
    HALFWIDTH_CENTER_4,
    HALFWIDTH_GRID_12,
    HALFWIDTH_PRIMARY_8,
    JT_PRIMARY_4,
    InfeasibleEditError,
    edit_halfwidth_whole_beat,
    match_local_halfwidth,
    perturb_median_beat,
)


def _quality_check(orig: np.ndarray, edited: np.ndarray, f: dict[str, float], m_orig: dict[str, float], local: bool) -> bool:
    m_ed = measure_t_line(edited, f, sign=m_orig["sign"])
    if not (np.isfinite(m_ed["peak"]) and np.isfinite(m_ed["tpk"]) and np.isfinite(m_ed["h1"])):
        return False
    if abs(m_ed["peak"] - m_orig["peak"]) > 0.01:
        return False
    if abs(m_ed["tpk"] - m_orig["tpk"]) > 1.0:
        return False
    if local:
        out_t = (T_MS < f["Ton"]) | (T_MS > f["Toff"])
        if float(np.max(np.abs(edited[out_t] - orig[out_t]))) > 0.01:
            return False
    return True


def _load_cohort_beats(cohort: str, ptbxl_root: Path, ptbxl_plus_root: Path, cache_root: Path):
    if cohort in ("fold9", "fold10"):
        fold = 9 if cohort == "fold9" else 10
        df = load_ptbxl_metadata(ptbxl_root, folds=(fold,))
        info_npz = np.load(cache_root / "ptbxl_beats/beats250_info.npz")
        beats_all = np.load(cache_root / "ptbxl_beats/beats250.npy", mmap_mode="r")
        id_map = {int(eid): idx for idx, eid in enumerate(info_npz["ecg_id"])}
        pos = np.array([id_map[int(eid)] for eid in df.index])
        beat_info = {k: info_npz[k][pos] for k in ("ok", "rr_ms", "quality")}
        plus = pd.read_csv(ptbxl_plus_root / "features/12sl_features.csv", index_col="ecg_id")
        rows, fids = select_ptbxl_edit_candidates(df, beat_info, plus, fold=fold, healthy_only=True)
        beats = np.asarray(beats_all[pos[rows]], dtype=np.float32)
        ids = df.index.to_numpy()[rows]
        ages = df["age"].to_numpy(float)[rows]
        return ids, ages, beats, fids

    if cohort == "chapman":
        meta = pd.read_csv(cache_root / "chapman_beats/chapman_meta.csv")
        beats_all = np.load(cache_root / "chapman_beats/chapman_beats250.npy", mmap_mode="r")
        det_offset = 0.0507354736328125  # R_amp_offset calibrated against 12SL
        keep_idx, fids = [], []
        for idx, row in meta.iterrows():
            if not (bool(row["ok"]) and not bool(row["bad_lead"])):
                continue
            if not (18.0 <= float(row["age"]) <= 89.0 and is_chapman_healthy_sinus(row["dx"])):
                continue
            f = {k: float(row[k]) for k in FIDUCIAL_KEYS}
            r_amp = float(row["R_amp_II"]) + det_offset
            if fiducials_eligible(f, float(row["rr_ms"]), r_amp):
                keep_idx.append(int(idx))
                fids.append(f)
        rows = np.asarray(keep_idx, dtype=int)
        beats = np.asarray(beats_all[rows], dtype=np.float32)
        return meta["record"].to_numpy()[rows], meta["age"].to_numpy(float)[rows], beats, fids

    raise ValueError(f"Unsupported cohort: {cohort}")


def evaluate_lead(
    lead: str,
    ids: np.ndarray,
    ages: np.ndarray,
    beats_12: np.ndarray,
    fids: list[dict[str, float]],
    models_root: Path,
) -> dict[str, object]:
    li = LEADS.index(lead)
    n = len(beats_12)
    nl = len(HALFWIDTH_GRID_12)
    b_lead = beats_12[:, li, :].astype(np.float64)

    ed_whole = np.zeros((n, nl, len(T_MS)), dtype=np.float32)
    ed_local = np.zeros((n, nl, len(T_MS)), dtype=np.float32)
    dx_whole = np.full((n, nl), np.nan, dtype=np.float64)
    dx_local = np.full((n, nl), np.nan, dtype=np.float64)
    ok_whole = np.zeros((n, nl), dtype=bool)
    ok_local = np.zeros((n, nl), dtype=bool)

    for i in range(n):
        y, f = b_lead[i], fids[i]
        m0 = measure_t_line(y, f)
        if not is_t_wave_eligible(m0, f):
            continue
        base_hw = m0["tpk"] - m0["h1"]
        for j, w in enumerate(HALFWIDTH_GRID_12):
            try:
                yw = edit_halfwidth_whole_beat(y, f, m0, w, side="up")
                if _quality_check(y, yw, f, m0, local=False):
                    mw = measure_t_line(yw, f, sign=m0["sign"])
                    d_w = (mw["tpk"] - mw["h1"]) - base_hw
                    if np.isfinite(d_w):
                        ed_whole[i, j] = yw.astype(np.float32)
                        dx_whole[i, j] = d_w
                        ok_whole[i, j] = True
                        try:
                            yl, _, d_l = match_local_halfwidth(y, f, m0, d_w, side="up")
                            if _quality_check(y, yl, f, m0, local=True):
                                ed_local[i, j] = yl.astype(np.float32)
                                dx_local[i, j] = d_l
                                ok_local[i, j] = True
                        except InfeasibleEditError:
                            pass
            except InfeasibleEditError:
                pass

    mono_w = np.all(np.diff(dx_whole, axis=1) > 0, axis=1)
    mono_l = np.all(np.diff(dx_local, axis=1) > 0, axis=1)
    common = ok_whole.all(axis=1) & ok_local.all(axis=1) & mono_w & mono_l
    idx_c = np.where(common)[0]

    # Run all 12 single-lead models for this lead
    prim_idx = [HALFWIDTH_GRID_12.index(w) for w in HALFWIDTH_PRIMARY_8]
    cent_idx = [HALFWIDTH_GRID_12.index(w) for w in HALFWIDTH_CENTER_4]

    orig_c = b_lead[idx_c].astype(np.float32)
    flat_w = ed_whole[idx_c].reshape(-1, len(T_MS))
    flat_l = ed_local[idx_c].reshape(-1, len(T_MS))

    # Also build uniform full-JT edits (+/-11.25, +/-22.5 ms)
    jt_edits = np.zeros((len(idx_c), len(JT_PRIMARY_4), len(T_MS)), dtype=np.float32)
    jt_ok = np.zeros((len(idx_c), len(JT_PRIMARY_4)), dtype=bool)
    for k_i, i in enumerate(idx_c):
        for j, d_jt in enumerate(JT_PRIMARY_4):
            try:
                jt_edits[k_i, j] = perturb_median_beat(b_lead[i], fids[i], {"QT": float(d_jt)})
                jt_ok[k_i, j] = True
            except (InfeasibleEditError, ValueError):
                pass
    flat_jt = jt_edits.reshape(-1, len(T_MS))

    settings_out: dict[str, object] = {}
    pvals_primary: list[tuple[str, float]] = []
    for arch in ("CNN", "ResNet"):
        for pop in ("all", "healthy"):
            seed_slopes_w, seed_slopes_l, seed_slopes_jt = [], [], []
            seed_cent_w, seed_cent_l = [], []
            for seed in (0, 1, 2):
                run_name = f"age_{lead}_{pop}_s{seed}"
                model = load_single_lead_model(arch, run_name, models_root=models_root)
                p0 = predict_single_lead(model, orig_c)
                pw = predict_single_lead(model, flat_w).reshape(len(idx_c), nl) - p0[:, None]
                pl = predict_single_lead(model, flat_l).reshape(len(idx_c), nl) - p0[:, None]
                pjt = predict_single_lead(model, flat_jt).reshape(len(idx_c), len(JT_PRIMARY_4)) - p0[:, None]

                seed_slopes_w.append(origin_slope_per_10ms(dx_whole[idx_c][:, prim_idx], pw[:, prim_idx]))
                seed_slopes_l.append(origin_slope_per_10ms(dx_local[idx_c][:, prim_idx], pl[:, prim_idx]))
                seed_cent_w.append(origin_slope_per_10ms(dx_whole[idx_c][:, cent_idx], pw[:, cent_idx]))
                seed_cent_l.append(origin_slope_per_10ms(dx_local[idx_c][:, cent_idx], pl[:, cent_idx]))

                ok_jt_all = jt_ok.all(axis=1)
                dx_jt = np.broadcast_to(np.asarray(JT_PRIMARY_4), (int(ok_jt_all.sum()), len(JT_PRIMARY_4)))
                seed_slopes_jt.append(origin_slope_per_10ms(dx_jt, pjt[ok_jt_all]))

            for method, arr_s, arr_c in (
                ("whole_beat", np.mean(seed_slopes_w, axis=0), np.mean(seed_cent_w, axis=0)),
                ("local", np.mean(seed_slopes_l, axis=0), np.mean(seed_cent_l, axis=0)),
            ):
                key = f"{lead}_{arch}_{method}_{pop}"
                s_prim = student_t_summary(arr_s)
                s_cent = student_t_summary(arr_c)
                settings_out[key] = {"primary_0p70_1p30": s_prim, "center_0p90_1p10": s_cent}
                pvals_primary.append((key, float(s_prim["p_t"])))

            settings_out[f"{lead}_{arch}_uniform_JT_{pop}"] = student_t_summary(np.mean(seed_slopes_jt, axis=0))

    adj = holm_adjust([p for _, p in pvals_primary])
    for (key, _), p_holm in zip(pvals_primary, adj):
        settings_out[key]["primary_0p70_1p30"]["p_holm"] = p_holm

    return {
        "lead": lead,
        "n_candidates": int(n),
        "n_common_all12": int(len(idx_c)),
        "common_fraction": float(len(idx_c) / n) if n else 0.0,
        "mean_dx_whole_ms": np.nanmean(dx_whole[idx_c], axis=0).tolist() if len(idx_c) else [],
        "settings": settings_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", choices=("fold9", "fold10", "chapman"), required=True)
    ap.add_argument("--ptbxl-root", type=Path, default=PTBXL_ROOT)
    ap.add_argument("--ptbxl-plus-root", type=Path, default=PTBXL_PLUS_ROOT)
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--models-root", type=Path, default=SINGLE_LEAD_MODELS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "synthetic_single_lead")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Optional candidate limit for smoke runs.")
    args = ap.parse_args()

    configure_cpu_runtime(threads=args.threads)
    t0 = time.time()
    ids, ages, beats, fids = _load_cohort_beats(args.cohort, args.ptbxl_root, args.ptbxl_plus_root, args.cache_root)
    if args.limit > 0:
        ids, ages, beats, fids = ids[: args.limit], ages[: args.limit], beats[: args.limit], fids[: args.limit]

    out = {"cohort": args.cohort, "grid_w": HALFWIDTH_GRID_12, "leads": {}}
    for lead in ("II", "V5"):
        out["leads"][lead] = evaluate_lead(lead, ids, ages, beats, fids, args.models_root)
        print(f"[{args.cohort} lead {lead}] common={out['leads'][lead]['n_common_all12']}/{len(ids)}")

    out["seconds"] = round(time.time() - t0, 2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"{args.cohort}_single_lead_dose_grid.json"
    out_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_file}")


if __name__ == "__main__":
    main()
