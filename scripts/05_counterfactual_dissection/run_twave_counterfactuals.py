#!/usr/bin/env python3
"""3-factor T-wave internal counterfactual dissection & 3-block exercise Shapley attribution.

Inside the +156 to +428 ms T-wave window (12 ms raised-cosine seams), separates:
  1. Pure peak-amplitude scaling (`amp_only`)
  2. Pure rigid temporal shifting by Δt_peak (`shift_only`)
  3. Amplitude-matched T-wave swapping retaining target timing and shape (`shape_time_no_amp`)
across ECGDMMLD 13.0 h drug contrasts (Figure 6D, Table 4, Table S10 Panel C) and optionally
USSTDB 98 squat pairs (Figure 5D, Table 3, Table S8 Panel C).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_age_state.beat_extraction import LEADS, T_MS, extract_median_beat_250, read_wfdb_12lead_mv
from ecg_age_state.dissection import (
    RAMP_MS,
    SEG6_CUTS,
    SEG6_NAMES,
    build_partition_masks,
    build_twave_counterfactuals,
    subject_averaged_mean_beat,
    summarize_paired_v5_differences,
)
from ecg_age_state.models import (
    configure_cpu_runtime,
    load_lead_model_groups,
    predict_lead_ensemble,
)
from ecg_age_state.paths import ECGDMMLD_ROOT, OUTPUTS_ROOT, SINGLE_LEAD_MODELS_ROOT
from ecg_age_state.stats_utils import bootstrap_mean_ci


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ecgdmmld-dir", type=Path, default=ECGDMMLD_ROOT)
    ap.add_argument("--models-root", type=Path, default=SINGLE_LEAD_MODELS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "dissection")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    configure_cpu_runtime(threads=args.threads)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_root = next(c for c in [args.ecgdmmld_dir / "raw"] + sorted(args.ecgdmmld_dir.glob("*/raw")) if c.is_dir())
    csv_path = next(c for c in [args.ecgdmmld_dir / "SCR-003.Clinical.Data.csv"] + sorted(args.ecgdmmld_dir.glob("*/SCR-003.Clinical.Data.csv")) if c.is_file())
    df = pd.read_csv(csv_path)
    arms = ["Placebo", "Dofetilide", "Mexiletine + Dofetilide", "Lidocaine + Dofetilide"]
    sub = df[df["TRTA"].isin(arms) & (df["TPT"] == 13.0)].copy().reset_index(drop=True)

    li_ii, li_v5 = LEADS.index("II"), LEADS.index("V5")
    beat_cache: dict[str, np.ndarray] = {}
    for _, row in sub.iterrows():
        eid = str(row["EGREFID"])
        sig, fs, _ = read_wfdb_12lead_mv(raw_root / str(int(row["RANDID"])) / eid)
        iso, _, _, _ = extract_median_beat_250(sig, fs)
        if iso is not None:
            beat_cache[eid] = iso

    groups_ii, ctrls_ii = load_lead_model_groups("II", models_root=args.models_root, include_controls=True)
    groups_v5, _ = load_lead_model_groups("V5", models_root=args.models_root, include_controls=False)
    w6 = build_partition_masks(T_MS, SEG6_CUTS, RAMP_MS)
    w_t = w6[SEG6_NAMES.index("T_wave")]

    out: dict[str, object] = {"ecgdmmld_twave_counterfactuals_13h": {}}
    mean_beats_npz: dict[str, np.ndarray] = {"t_ms": T_MS}

    for label, arm_a, arm_b in (
        ("MexiCombo_vs_Dof_13h", "Dofetilide", "Mexiletine + Dofetilide"),
        ("LidoCombo_vs_Dof_13h", "Dofetilide", "Lidocaine + Dofetilide"),
        ("MexiCombo_vs_Placebo_13h", "Placebo", "Mexiletine + Dofetilide"),
        ("LidoCombo_vs_Placebo_13h", "Placebo", "Lidocaine + Dofetilide"),
        ("Dof_vs_Placebo_13h", "Placebo", "Dofetilide"),
    ):
        a_ii, b_ii, a_v5, b_v5, s_ids = [], [], [], [], []
        for sid in sorted(sub["RANDID"].unique()):
            ga = [e for e in sub[(sub["RANDID"] == sid) & (sub["TRTA"] == arm_a)]["EGREFID"] if e in beat_cache]
            gb = [e for e in sub[(sub["RANDID"] == sid) & (sub["TRTA"] == arm_b)]["EGREFID"] if e in beat_cache]
            for i_p in range(min(len(ga), len(gb))):
                a_ii.append(beat_cache[ga[i_p]][li_ii])
                b_ii.append(beat_cache[gb[i_p]][li_ii])
                a_v5.append(beat_cache[ga[i_p]][li_v5])
                b_v5.append(beat_cache[gb[i_p]][li_v5])
                s_ids.append(int(sid))

        A_ii, B_ii = np.stack(a_ii), np.stack(b_ii)
        A_v5, B_v5 = np.stack(a_v5), np.stack(b_v5)
        cf_ii, st_ii = build_twave_counterfactuals(A_ii, B_ii, T_MS, w_t)
        cf_v5, st_v5 = build_twave_counterfactuals(A_v5, B_v5, T_MS, w_t)

        s_arr = np.asarray(s_ids, dtype=int)
        if label == "MexiCombo_vs_Placebo_13h":
            mean_beats_npz["Mexi_pl_ii"] = subject_averaged_mean_beat(A_ii, s_arr)
            mean_beats_npz["Mexi_cb_ii"] = subject_averaged_mean_beat(cf_ii["shape_time_no_amp"], s_arr)
            mean_beats_npz["Mexi_pl_v5"] = subject_averaged_mean_beat(A_v5, s_arr)
            mean_beats_npz["Mexi_cb_v5"] = subject_averaged_mean_beat(cf_v5["shape_time_no_amp"], s_arr)
            out["fig6d_paired_v5_summary"] = out.get("fig6d_paired_v5_summary", {})
            out["fig6d_paired_v5_summary"]["Mexi"] = {
                "n_subjects": int(len(np.unique(s_arr))),
                **summarize_paired_v5_differences(T_MS, mean_beats_npz["Mexi_pl_v5"], mean_beats_npz["Mexi_cb_v5"]),
            }
        elif label == "LidoCombo_vs_Placebo_13h":
            mean_beats_npz["Lido_pl_ii"] = subject_averaged_mean_beat(A_ii, s_arr)
            mean_beats_npz["Lido_cb_ii"] = subject_averaged_mean_beat(cf_ii["shape_time_no_amp"], s_arr)
            mean_beats_npz["Lido_pl_v5"] = subject_averaged_mean_beat(A_v5, s_arr)
            mean_beats_npz["Lido_cb_v5"] = subject_averaged_mean_beat(cf_v5["shape_time_no_amp"], s_arr)
            out["fig6d_paired_v5_summary"] = out.get("fig6d_paired_v5_summary", {})
            out["fig6d_paired_v5_summary"]["Lido"] = {
                "n_subjects": int(len(np.unique(s_arr))),
                **summarize_paired_v5_differences(T_MS, mean_beats_npz["Lido_pl_v5"], mean_beats_npz["Lido_cb_v5"]),
            }

        pa_ii = predict_lead_ensemble(A_ii, groups_ii, ctrls_ii)
        pb_ii = predict_lead_ensemble(B_ii, groups_ii, ctrls_ii)
        pa_v5 = predict_lead_ensemble(A_v5, groups_v5, None)
        pb_v5 = predict_lead_ensemble(B_v5, groups_v5, None)

        def _subj_stats(d_ii, d_v5):
            sb8 = 0.5 * (d_ii["II_four"] + d_v5["V5_four"])
            df_s = pd.DataFrame(
                {"s": s_ids, "SB8": sb8, "II4": d_ii["II_four"], "V54": d_v5["V5_four"], "ctrl_QT": d_ii["ctrl_QT_Int_Global_II"]}
            ).groupby("s").mean()
            return {c: bootstrap_mean_ci(df_s[c].to_numpy()) for c in df_s.columns}

        entry = {
            "total_direct_13h": _subj_stats({k: pb_ii[k] - pa_ii[k] for k in pa_ii}, {k: pb_v5[k] - pa_v5[k] for k in pa_v5}),
            "wave_stats_II": st_ii,
            "wave_stats_V5": st_v5,
        }
        for cname in cf_ii:
            pi = predict_lead_ensemble(cf_ii[cname], groups_ii, ctrls_ii)
            pv = predict_lead_ensemble(cf_v5[cname], groups_v5, None)
            entry[cname] = _subj_stats({k: pi[k] - pa_ii[k] for k in pa_ii}, {k: pv[k] - pa_v5[k] for k in pa_v5})
        out["ecgdmmld_twave_counterfactuals_13h"][label] = entry

    out["seconds"] = round(time.time() - t0, 2)
    (args.out_dir / "twave_counterfactuals.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.out_dir / "fig6d_mean_beats.npz", **mean_beats_npz)
    print(f"Saved T-wave counterfactuals and group-mean beat overlays -> {args.out_dir}")


if __name__ == "__main__":
    main()
