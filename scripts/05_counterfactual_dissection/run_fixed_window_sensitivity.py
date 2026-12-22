#!/usr/bin/env python3
"""Fixed single-beat window truncation sensitivity audit on USSTDB (Table S8 Panel D).

Tests whether post-squat AI-ECG age elevation persists when clamping both resting and
post-squat beats identically independent of RR interval:
  - RR-isolated input clamped outside [-200, +400] ms (main text sensitivity estimate)
  - Untruncated 1-second beats clamped at fixed [-200, +400] ms and [-160, +360] ms
  - Individualized [P_on - 30, T_off + 30] ms window (union of rest and post-squat)
  - 3-block exact Shapley attribution on the clamped [-200, +400] ms input
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ecg_age_state.beat_extraction import T_MS, clamp_beat_fixed_window, pair_usstdb_chronological
from ecg_age_state.dissection import (
    RAMP_MS,
    SEG3_CUTS,
    SEG3_NAMES,
    build_partition_masks,
    compose_subset_waveforms,
    decompose_shapley_predictions,
    precompute_shapley_subsets,
)
from ecg_age_state.models import configure_cpu_runtime, load_lead_model_groups, predict_lead_ensemble
from ecg_age_state.paths import OUTPUTS_ROOT, SINGLE_LEAD_MODELS_ROOT, USSTDB_ROOT
from ecg_age_state.stats_utils import bootstrap_mean_ci


def evaluate_fixed_windows(
    pre_raw: np.ndarray,
    post_raw: np.ndarray,
    pre_iso: np.ndarray,
    post_iso: np.ndarray,
    groups_ii: dict,
    ctrls_ii: dict,
) -> dict[str, object]:
    """Evaluate all fixed single-beat windows and clamped 3-block Shapley attribution."""
    out: dict[str, object] = {}

    def _summarize(a: np.ndarray, b: np.ndarray) -> dict[str, object]:
        pa = predict_lead_ensemble(a, groups_ii, ctrls_ii)
        pb = predict_lead_ensemble(b, groups_ii, ctrls_ii)
        return {
            mk: bootstrap_mean_ci(pb[mk] - pa[mk])
            for mk in ("II_four", "II_all2", "II_healthy2", "ctrl_QT_Int_Global_II")
        }

    out["rr_isolated"] = _summarize(pre_iso, post_iso)

    rr_clamped_a = np.stack([clamp_beat_fixed_window(x, -200.0, 400.0) for x in pre_iso])
    rr_clamped_b = np.stack([clamp_beat_fixed_window(x, -200.0, 400.0) for x in post_iso])
    out["rr_clamped_m200_p400"] = _summarize(rr_clamped_a, rr_clamped_b)

    for key, (lo, hi) in (("fixed_m200_p400", (-200.0, 400.0)), ("fixed_m160_p360", (-160.0, 360.0))):
        fa = np.stack([clamp_beat_fixed_window(x, lo, hi) for x in pre_raw])
        fb = np.stack([clamp_beat_fixed_window(x, lo, hi) for x in post_raw])
        out[key] = _summarize(fa, fb)

    # Individualized [P_on - 30, T_off + 30] ms window using positive-control interval CNNs
    pa0 = predict_lead_ensemble(pre_iso, groups_ii, ctrls_ii)
    pb0 = predict_lead_ensemble(post_iso, groups_ii, ctrls_ii)
    p_on_a = -0.45 * pa0["ctrl_QRS_Dur_Global_II"] - pa0["ctrl_PR_Int_Global_II"]
    p_on_b = -0.45 * pb0["ctrl_QRS_Dur_Global_II"] - pb0["ctrl_PR_Int_Global_II"]
    t_off_a = 0.55 * pa0["ctrl_QRS_Dur_Global_II"] + (pa0["ctrl_QT_Int_Global_II"] - pa0["ctrl_QRS_Dur_Global_II"])
    t_off_b = 0.55 * pb0["ctrl_QRS_Dur_Global_II"] + (pb0["ctrl_QT_Int_Global_II"] - pb0["ctrl_QRS_Dur_Global_II"])
    ind_lo = np.minimum(p_on_a, p_on_b) - 30.0
    ind_hi = np.maximum(t_off_a, t_off_b) + 30.0
    ia = np.stack([clamp_beat_fixed_window(pre_raw[i], float(ind_lo[i]), float(ind_hi[i])) for i in range(len(pre_raw))])
    ib = np.stack([clamp_beat_fixed_window(post_raw[i], float(ind_lo[i]), float(ind_hi[i])) for i in range(len(post_raw))])
    out["fixed_individualized"] = _summarize(ia, ib)

    # Clamped 3-block exact Shapley attribution
    w3 = build_partition_masks(T_MS, SEG3_CUTS, RAMP_MS)
    bits, shap_w = precompute_shapley_subsets(len(SEG3_NAMES))
    preds = predict_lead_ensemble(compose_subset_waveforms(rr_clamped_a, rr_clamped_b, w3, bits), groups_ii, ctrls_ii)
    shap_out = {}
    for mk in ("II_four", "II_all2", "II_healthy2"):
        dec = decompose_shapley_predictions(preds[mk], len(rr_clamped_a), shap_w)
        shap_out[mk] = {nm: bootstrap_mean_ci(dec["shapley"][:, k]) for k, nm in enumerate(SEG3_NAMES)}
    out["rr_clamped_m200_p400_3block_shapley"] = shap_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--usstdb-dir", type=Path, default=USSTDB_ROOT)
    ap.add_argument("--models-root", type=Path, default=SINGLE_LEAD_MODELS_ROOT)
    ap.add_argument("--out-json", type=Path, default=OUTPUTS_ROOT / "dissection/fixed_window_sensitivity.json")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    configure_cpu_runtime(threads=args.threads)
    t0 = time.time()

    # Reuse the USSTDB loader from step 04
    import importlib.util

    loader_path = Path(__file__).resolve().parents[1] / "04_invivo_perturbations/run_usstdb_exercise.py"
    spec = importlib.util.spec_from_file_location("run_usstdb_exercise", loader_path)
    uss = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(uss)

    reg, by_file = uss.load_usstdb_pairs(args.usstdb_dir)
    pre_raw, post_raw, pre_iso, post_iso = [], [], [], []
    for pinfo in pair_usstdb_chronological(reg, by_file):
        pre_f, post_f = pinfo["pre_file"], pinfo["post_file"]
        pre_raw.append(by_file[pre_f]["med250"])
        post_raw.append(by_file[post_f]["med250"])
        pre_iso.append(by_file[pre_f]["iso"])
        post_iso.append(by_file[post_f]["iso"])

    groups_ii, ctrls_ii = load_lead_model_groups("II", models_root=args.models_root, include_controls=True)
    res = evaluate_fixed_windows(
        np.stack(pre_raw), np.stack(post_raw), np.stack(pre_iso), np.stack(post_iso), groups_ii, ctrls_ii
    )
    res["seconds"] = round(time.time() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved fixed-window truncation sensitivity -> {args.out_json}")


if __name__ == "__main__":
    main()
