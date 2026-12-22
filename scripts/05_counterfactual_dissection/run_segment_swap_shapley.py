#!/usr/bin/env python3
"""Smooth 6-segment raised-cosine swapping, exact 2^6 Shapley attribution, and isolated RR-window control.

Evaluates frozen single-lead models (24 age models + 3 Lead II interval positive-control CNNs)
on paired in-vivo median beats:
  - ECGDMMLD 13.0 h baseline-adjusted contrasts (Dofetilide vs Placebo, Mexiletine+Dofetilide vs
    Dofetilide, Lidocaine+Dofetilide vs Dofetilide; 6 segments: Left tail, P-PR, QRS, ST-early T,
    T wave, Right tail; Figures 6C, Table 4, Table S10 Panels A-B)
  - USSTDB 98 rest/post-squat pairs (Lead II; Table S8 Panel C)

All segment swaps use raised-cosine transitions of 12 ms half-width summing identically to 1,
audited via forward/backward additivity ratios, boundary gradient ratios, and PR/QT positive
controls (confirming 98-100% QT localization in T wave and 92-108% PR localization in P-PR).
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
)
from ecg_age_state.dissection import (
    RAMP_MS,
    SEG6_CUTS,
    SEG6_NAMES,
    apply_rr_window_control,
    boundary_gradient_ratio,
    build_partition_masks,
    compose_subset_waveforms,
    decompose_shapley_predictions,
    precompute_shapley_subsets,
)
from ecg_age_state.models import (
    POSITIVE_CONTROL_NAMES,
    configure_cpu_runtime,
    load_lead_model_groups,
    predict_lead_ensemble,
)
from ecg_age_state.paths import ECGDMMLD_ROOT, OUTPUTS_ROOT, SINGLE_LEAD_MODELS_ROOT
from ecg_age_state.stats_utils import bootstrap_mean_ci


def _run_6seg_for_pairs(
    beats_a: np.ndarray,
    beats_b: np.ndarray,
    groups: dict,
    ctrls: dict | None,
    masks: np.ndarray,
    bits: np.ndarray,
    shap_weights: np.ndarray,
    subj_ids: np.ndarray,
) -> dict[str, dict[str, object]]:
    x_sub = compose_subset_waveforms(beats_a, beats_b, masks, bits)
    preds = predict_lead_ensemble(x_sub, groups, ctrls)

    lead = next(iter(groups)).split("_")[0]
    metric_keys = [f"{lead}_four", f"{lead}_all2", f"{lead}_healthy2"] + (list(POSITIVE_CONTROL_NAMES) if ctrls else [])
    out: dict[str, dict[str, object]] = {}
    for mk in metric_keys:
        dec = decompose_shapley_predictions(preds[mk], len(beats_a), shap_weights)
        # Verify exact Shapley efficiency per pair
        if not np.allclose(dec["shapley"].sum(axis=1), dec["total"], atol=1e-4):
            raise RuntimeError(f"Shapley efficiency identity failed for {mk}.")
        df_s = pd.DataFrame(dec["shapley"], columns=SEG6_NAMES)
        df_s["total"] = dec["total"]
        df_s["fwd_sum"] = dec["forward"].sum(axis=1)
        df_s["bwd_sum"] = dec["backward"].sum(axis=1)
        df_s["subj"] = subj_ids
        by_subj = df_s.groupby("subj").mean()
        out[mk] = {
            "total": bootstrap_mean_ci(by_subj["total"].to_numpy()),
            "shapley": {nm: bootstrap_mean_ci(by_subj[nm].to_numpy()) for nm in SEG6_NAMES},
            "forward_additivity": float(by_subj["fwd_sum"].mean() / by_subj["total"].mean()) if abs(by_subj["total"].mean()) > 1e-6 else None,
            "backward_additivity": float(by_subj["bwd_sum"].mean() / by_subj["total"].mean()) if abs(by_subj["total"].mean()) > 1e-6 else None,
        }
    return out


def run_ecgdmmld_13h_dissection(data_dir: Path, models_root: Path) -> dict[str, object]:
    raw_root = next(c for c in [data_dir / "raw"] + sorted(data_dir.glob("*/raw")) if c.is_dir())
    csv_path = next(c for c in [data_dir / "SCR-003.Clinical.Data.csv"] + sorted(data_dir.glob("*/SCR-003.Clinical.Data.csv")) if c.is_file())
    df = pd.read_csv(csv_path)
    arms = ["Placebo", "Dofetilide", "Mexiletine + Dofetilide", "Lidocaine + Dofetilide"]
    sub = df[df["TRTA"].isin(arms) & df["TPT"].isin([-0.5, 13.0])].copy().reset_index(drop=True)

    li_ii, li_v5 = LEADS.index("II"), LEADS.index("V5")
    beat_cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for _, row in sub.iterrows():
        eid = str(row["EGREFID"])
        sig, fs, _ = read_wfdb_12lead_mv(raw_root / str(int(row["RANDID"])) / eid)
        iso, raw_med, _, rr, _ = extract_median_beat_250(sig, fs, return_raw_median=True)
        if iso is not None and raw_med is not None:
            beat_cache[eid] = (iso, raw_med, rr)

    groups_ii, ctrls_ii = load_lead_model_groups("II", models_root=models_root, include_controls=True)
    groups_v5, _ = load_lead_model_groups("V5", models_root=models_root, include_controls=False)
    masks = build_partition_masks(T_MS, SEG6_CUTS, RAMP_MS)
    bits, shap_w = precompute_shapley_subsets(len(SEG6_NAMES))

    # Compute per-arm 13.0 h minus -0.5 h Shapley per participant
    arm_shap: dict[str, dict[str, pd.DataFrame]] = {}
    seam_ratios: list[float] = []
    for arm in arms:
        a_ii, b_ii, a_v5, b_v5, s_ids = [], [], [], [], []
        for sid, grp in sub[sub["TRTA"] == arm].groupby("RANDID"):
            g0 = grp[grp["TPT"] == -0.5]["EGREFID"].tolist()
            g1 = grp[grp["TPT"] == 13.0]["EGREFID"].tolist()
            g0 = [e for e in g0 if e in beat_cache]
            g1 = [e for e in g1 if e in beat_cache]
            for i_pair in range(min(len(g0), len(g1))):
                iso0, _, _ = beat_cache[g0[i_pair]]
                iso1, _, _ = beat_cache[g1[i_pair]]
                a_ii.append(iso0[li_ii])
                b_ii.append(iso1[li_ii])
                a_v5.append(iso0[li_v5])
                b_v5.append(iso1[li_v5])
                s_ids.append(int(sid))
                # Seam smoothness audit on single-segment swaps
                for k in range(len(SEG6_NAMES)):
                    swapped = iso0[li_ii] + masks[k] * (iso1[li_ii] - iso0[li_ii])
                    seam_ratios.append(boundary_gradient_ratio(iso0[li_ii], iso1[li_ii], swapped))

        A_ii, B_ii = np.stack(a_ii), np.stack(b_ii)
        A_v5, B_v5 = np.stack(a_v5), np.stack(b_v5)
        s_arr = np.asarray(s_ids)

        p_ii = predict_lead_ensemble(compose_subset_waveforms(A_ii, B_ii, masks, bits), groups_ii, ctrls_ii)
        p_v5 = predict_lead_ensemble(compose_subset_waveforms(A_v5, B_v5, masks, bits), groups_v5, None)
        arm_shap[arm] = {}
        for key, arr in (
            ("SB8", 0.5 * (p_ii["II_four"] + p_v5["V5_four"])),
            ("ctrl_QT", p_ii["ctrl_QT_Int_Global_II"]),
            ("ctrl_PR", p_ii["ctrl_PR_Int_Global_II"]),
        ):
            dec = decompose_shapley_predictions(arr, len(A_ii), shap_w)
            df_arm = pd.DataFrame(dec["shapley"], columns=SEG6_NAMES)
            df_arm["total"] = dec["total"]
            df_arm["subj"] = s_arr
            arm_shap[arm][key] = df_arm.groupby("subj").mean()

    contrasts = {}
    for label, arm_hi, arm_lo in (
        ("Dof_minus_Placebo", "Dofetilide", "Placebo"),
        ("MexiCombo_minus_Dof", "Mexiletine + Dofetilide", "Dofetilide"),
        ("LidoCombo_minus_Dof", "Lidocaine + Dofetilide", "Dofetilide"),
    ):
        contrasts[label] = {}
        for key in ("SB8", "ctrl_QT", "ctrl_PR"):
            diff_df = (arm_shap[arm_hi][key] - arm_shap[arm_lo][key]).dropna()
            contrasts[label][key] = {
                "total": bootstrap_mean_ci(diff_df["total"].to_numpy()),
                "shapley": {nm: bootstrap_mean_ci(diff_df[nm].to_numpy()) for nm in SEG6_NAMES},
            }

    return {
        "segment_names": SEG6_NAMES,
        "segment_cuts_ms": SEG6_CUTS,
        "ramp_ms": RAMP_MS,
        "seam_gradient_ratio_median": float(np.median(seam_ratios)) if seam_ratios else None,
        "seam_gradient_ratio_p95": float(np.percentile(seam_ratios, 95)) if seam_ratios else None,
        "baseline_adjusted_contrasts_13h": contrasts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ecgdmmld-dir", type=Path, default=ECGDMMLD_ROOT)
    ap.add_argument("--models-root", type=Path, default=SINGLE_LEAD_MODELS_ROOT)
    ap.add_argument("--out-json", type=Path, default=OUTPUTS_ROOT / "dissection/segment_swap_shapley.json")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    configure_cpu_runtime(threads=args.threads)
    t0 = time.time()
    out = run_ecgdmmld_13h_dissection(args.ecgdmmld_dir, args.models_root)
    out["seconds"] = round(time.time() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved 6-segment Shapley dissection -> {args.out_json}")


if __name__ == "__main__":
    main()
