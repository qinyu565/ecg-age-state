#!/usr/bin/env python3
"""Reproduce Main Figure 5: Physiological perturbations (placebo time-of-day drift & acute squat dissection).

Inputs (aggregate summaries ONLY, zero participant-level CSVs):
  - RESULTS_ROOT/invivo/invivo_recompute.json
  - RESULTS_ROOT/dissection/segment_swap_results.json
  - RESULTS_ROOT/dissection/mechanism_deepdive.json

Outputs (under OUTPUTS_ROOT/figures/Figure_5/):
  - Figure_5.pdf, Figure_5.png (plus Figure_5.tiff with --tiff), Figure_5_source_data.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT


def build_placebo_trajectory_from_summary(pl_block: dict) -> pd.DataFrame:
    """Build full-day placebo trajectory (-0.5 h to 24 h) directly from aggregate bootstrap summary."""
    b_off = pl_block["baseline_offset_placebo_minus_other"]
    rows = [
        {
            "tpt_h": -0.5,
            "n_own": int(b_off["n"]),
            "own_mean": 0.0,
            "own_lo": 0.0,
            "own_hi": 0.0,
            "n_other": int(b_off["n"]),
            "other_mean": float(b_off["mean"]),
            "other_lo": float(b_off["lo"]),
            "other_hi": float(b_off["hi"]),
        }
    ]
    for k in sorted(pl_block["curve"].keys(), key=float):
        bo = pl_block["curve"][k]["own"]
        bt = pl_block["curve"][k]["other_period"]
        rows.append(
            {
                "tpt_h": float(k),
                "n_own": int(bo["n"]),
                "own_mean": float(bo["mean"]),
                "own_lo": float(bo["lo"]),
                "own_hi": float(bo["hi"]),
                "n_other": int(bt["n"]),
                "other_mean": float(bt["mean"]),
                "other_lo": float(bt["lo"]),
                "other_hi": float(bt["hi"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Figure_5")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inv = json.loads((args.results_root / "invivo/invivo_recompute.json").read_text(encoding="utf-8"))
    swap = json.loads((args.results_root / "dissection/segment_swap_results.json").read_text(encoding="utf-8"))
    deep = json.loads((args.results_root / "dissection/mechanism_deepdive.json").read_text(encoding="utf-8"))

    pl_rdvq = inv["placebo"]["ECGRDVQ"]["pred_Lima"]
    pl_dmm = inv["placebo"]["ECGDMMLD"]["pred_Lima"]
    tr_rdvq = build_placebo_trajectory_from_summary(pl_rdvq)
    tr_dmm = build_placebo_trajectory_from_summary(pl_dmm)

    uss = inv["usstdb"]
    rr_ctrl = swap["usstdb"]["rr_window_only_control"]["II_four"]
    b3 = deep["usstdb_deepdive"]["coarse_3block"]
    tcf = deep["usstdb_deepdive"]["twave_counterfactuals"]

    csv_path = args.out_dir / "Figure_5_source_data.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "cohort_or_group", "x_or_metric", "n", "mean", "ci95_lo_or_min", "ci95_hi_or_max", "uncertainty_type"])
        for label, df_tr in [("A_ECGRDVQ_placebo", tr_rdvq), ("B_ECGDMMLD_placebo", tr_dmm)]:
            for _, r in df_tr.iterrows():
                w.writerow([label, "own_baseline", f"{r.tpt_h:g}h", int(r.n_own), f"{r.own_mean:.4f}", f"{r.own_lo:.4f}", f"{r.own_hi:.4f}", "bootstrap_95CI_2000_seed42"])
                w.writerow([label, "other_period_ref", f"{r.tpt_h:g}h", int(r.n_other), f"{r.other_mean:.4f}", f"{r.other_lo:.4f}", f"{r.other_hi:.4f}", "bootstrap_95CI_2000_seed42"])
        syn = uss["synthetic_expectation"]
        jt_lo, jt_hi = min(syn["jt_expected"]), max(syn["jt_expected"])
        hw_lo, hw_hi = min(syn["half_width_expected"]), max(syn["half_width_expected"])
        for nm, n, m, lo, hi, ut in [
            ("All-ECG models (2 groups)", uss["all2"]["n"], uss["all2"]["mean"], uss["all2"]["lo"], uss["all2"]["hi"], "bootstrap_95CI"),
            ("4-model mean (lead II)", uss["four"]["n"], uss["four"]["mean"], uss["four"]["lo"], uss["four"]["hi"], "bootstrap_95CI"),
            ("Healthy-only models (2 groups)", uss["healthy2"]["n"], uss["healthy2"]["mean"], uss["healthy2"]["lo"], uss["healthy2"]["hi"], "bootstrap_95CI"),
            ("Isolated RR-window control", rr_ctrl["n"], rr_ctrl["mean"], rr_ctrl["lo"], rr_ctrl["hi"], "bootstrap_95CI"),
            ("Synthetic JT expectation (-26.8 ms)", 4, syn["jt_expected_mean"], jt_lo, jt_hi, "4_model_slope_range"),
            ("Synthetic half-width expectation (-13.8 ms)", 4, syn["half_width_expected_mean"], hw_lo, hw_hi, "4_model_slope_range"),
        ]:
            w.writerow(["C_USSTDB_squat_vs_controls", nm, "delta_age_yr", n, f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}", ut])
        for grp_label, grp_key in [("All-ECG", "II_all2"), ("4-model mean", "II_four"), ("Healthy-only", "II_healthy2")]:
            for seg_key in ["Atrial_PR[-400,-48]", "QRS_ST[-48,+156]", "T_and_Tail[+156,+596]"]:
                v = b3[grp_key]["shapley"][seg_key]
                w.writerow(["D_USSTDB_3block_Shapley", grp_label, seg_key, v["n"], f"{v['mean']:.4f}", f"{v['lo']:.4f}", f"{v['hi']:.4f}", "bootstrap_95CI"])
        for cf_label, cf_key in [("Pure temporal shift (QT -19.0 ms)", "shift_only"), ("Pure amplitude reduction", "amp_only")]:
            v = tcf[cf_key]["II_four"]
            w.writerow(["D_USSTDB_Twave_CF", "4-model mean", cf_label, v["n"], f"{v['mean']:.4f}", f"{v['lo']:.4f}", f"{v['hi']:.4f}", "bootstrap_95CI"])

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.95,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )

    C_TEXT, C_MUTED, C_NAVY, C_BLUE, C_SKY = "#1C2833", "#566573", "#1B4F72", "#2E86C1", "#5DADE2"
    C_ORANGE, C_AMBER, C_TEAL, C_SLATE, C_WIN, C_GRID = "#D35400", "#B9770E", "#247A6B", "#5D6D7E", "#E8F1F8", "#ECEFF1"

    fig = plt.figure(figsize=(11.6, 9.5), facecolor="white")
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.075, right=0.975, top=0.905, bottom=0.555, wspace=0.16)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.155, right=0.975, top=0.455, bottom=0.075, wspace=0.44)

    panel_specs = [
        ("A", "ECGRDVQ placebo (n = 22)", tr_rdvq, (6.0, 7.0), "6–7 h", pl_rdvq["afternoon_primary"]["own"], pl_rdvq["afternoon_primary"]["other_period"], "P < 0.001"),
        ("B", "ECGDMMLD placebo (n = 20)", tr_dmm, (6.5, 7.0), "6.5–7.0 h", pl_dmm["afternoon_primary"]["own"], pl_dmm["afternoon_primary"]["other_period"], "Holm P = 0.003"),
    ]
    for col_i, (letter, title, tr, win_rng, win_lbl, stat_own, stat_oth, p_str) in enumerate(panel_specs):
        ax = fig.add_subplot(gs_top[0, col_i])
        ax.axvspan(win_rng[0], win_rng[1], color=C_WIN, zorder=0)
        ax.axvline(win_rng[0], color="#8FB4D4", lw=0.75, ls="--", zorder=1)
        ax.axvline(win_rng[1], color="#8FB4D4", lw=0.75, ls="--", zorder=1)
        ax.axhline(0.0, color=C_MUTED, lw=0.85, ls=":", zorder=1)
        ax.fill_between(tr["tpt_h"], tr["own_lo"], tr["own_hi"], color=C_NAVY, alpha=0.17, lw=0, zorder=2)
        ax.plot(tr["tpt_h"], tr["own_mean"], color=C_NAVY, lw=2.0, marker="o", ms=4.5, mfc=C_NAVY, mec="white", mew=0.6, zorder=4)
        ax.plot(tr["tpt_h"], tr["other_mean"], color=C_ORANGE, lw=1.45, ls="--", marker="s", ms=3.8, mfc="white", mec=C_ORANGE, mew=1.15, zorder=3)
        ax.set_xlim(-1.2, 25.0)
        ax.set_ylim(-5.6, 3.6)
        ax.set_xticks([0, 2, 4, 6, 8, 12, 14, 24])
        ax.set_yticks([-5, -4, -3, -2, -1, 0, 1, 2, 3])
        ax.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("Time from morning dosing, hours", fontsize=9.2, color=C_TEXT)
        if col_i == 0:
            ax.set_ylabel("Δ Predicted 12-lead ECG age, years", fontsize=9.2, color=C_TEXT)
        ax.tick_params(labelsize=8.4, colors=C_TEXT)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(np.mean(win_rng), 3.25, f"Primary\n{win_lbl}", ha="center", va="top", fontsize=7.3, color=C_NAVY, weight="bold", linespacing=1.15)
        callout = (f"Afternoon ({win_lbl}):\nOwn base: {stat_own['mean']:+.2f} y ({p_str})\nOther-period ref: {stat_oth['mean']:+.2f} y").replace("-", "−")
        ax.text(0.97, 0.06, callout, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, color=C_TEXT, linespacing=1.32, bbox=dict(boxstyle="round,pad=0.38", fc="#FAFBFD", ec="#CBD5E0", lw=0.8))
        ax.text(-0.11 if col_i == 0 else -0.08, 1.07, letter, transform=ax.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
        ax.text(-0.04 if col_i == 0 else -0.01, 1.07, title, transform=ax.transAxes, fontsize=9.8, weight="bold", color=C_TEXT, va="bottom")

    leg_handles = [
        Line2D([], [], color=C_NAVY, lw=2.0, marker="o", ms=5.0, mfc=C_NAVY, mec="white", mew=0.6),
        Line2D([], [], color=C_ORANGE, lw=1.45, ls="--", marker="s", ms=4.3, mfc="white", mec=C_ORANGE, mew=1.15),
        Patch(fc=C_WIN, ec="#8FB4D4", ls="--", lw=0.8),
    ]
    fig.legend(leg_handles, ["Primary: own −0.5 h baseline (mean, 95% bootstrap CI)", "Sensitivity: other-period baseline", "Afternoon primary window"], loc="upper center", bbox_to_anchor=(0.525, 0.985), ncol=3, fontsize=8.2, frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE4", handlelength=2.4, columnspacing=1.6)

    axC = fig.add_subplot(gs_bot[0, 0])
    syn = uss["synthetic_expectation"]
    jt_lo, jt_hi = min(syn["jt_expected"]), max(syn["jt_expected"])
    hw_lo, hw_hi = min(syn["half_width_expected"]), max(syn["half_width_expected"])
    c_items = [
        ("All-ECG models\n(2 groups)", uss["all2"]["mean"], uss["all2"]["lo"], uss["all2"]["hi"], C_ORANGE, "obs"),
        ("4-model mean\n(lead II)", uss["four"]["mean"], uss["four"]["lo"], uss["four"]["hi"], C_NAVY, "obs"),
        ("Healthy-only models\n(2 groups)", uss["healthy2"]["mean"], uss["healthy2"]["lo"], uss["healthy2"]["hi"], C_BLUE, "obs"),
        ("Isolated RR-window\ncontrol", rr_ctrl["mean"], rr_ctrl["lo"], rr_ctrl["hi"], C_SLATE, "ctrl"),
        ("Synthetic JT exp.\n(ΔJT −26.8 ms)", syn["jt_expected_mean"], jt_lo, jt_hi, C_TEAL, "syn"),
        ("Synthetic half-width\n(ΔHW −13.8 ms; n = 94)", syn["half_width_expected_mean"], hw_lo, hw_hi, "#1B7A78", "syn"),
    ]
    y_pos = np.array([6.0, 4.95, 3.9, 2.55, 1.35, 0.3])
    axC.axvline(0.0, color=C_MUTED, lw=0.95, ls="--", zorder=1)
    axC.axhline(3.22, color="#D5DCE4", lw=0.85, ls=":", zorder=0)
    axC.axhline(1.95, color="#D5DCE4", lw=0.85, ls=":", zorder=0)
    axC.xaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    axC.set_axisbelow(True)
    for yp, (lbl, m, lo, hi, col, kind) in zip(y_pos, c_items):
        if kind == "syn":
            axC.barh(yp, m, height=0.62, facecolor="white", edgecolor=col, lw=1.4, hatch="///", alpha=0.95, zorder=2)
            axC.errorbar(m, yp, xerr=[[m - lo], [hi - m]], fmt="D", color=col, ms=4.8, mfc="white", mec=col, mew=1.3, elinewidth=1.4, capsize=3, zorder=4)
        else:
            axC.barh(yp, m, height=0.62, color=col, alpha=0.88 if kind == "obs" else 0.78, edgecolor="none", zorder=2)
            axC.errorbar(m, yp, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=C_TEXT, elinewidth=1.25, capsize=3, zorder=4)
        txt = f"{m:+.2f} y".replace("-", "−")
        if m >= 0:
            axC.text(hi + 0.22, yp, txt, ha="left", va="center", fontsize=8.0, weight="bold", color=col if kind != "ctrl" else C_TEXT)
        else:
            axC.text(lo - 0.22, yp, txt, ha="right", va="center", fontsize=8.0, weight="bold", color=col)
    axC.set_yticks(y_pos)
    axC.set_yticklabels([x[0] for x in c_items], fontsize=8.1, color=C_TEXT)
    axC.set_xlim(-6.5, 9.5)
    axC.set_ylim(-0.4, 7.05)
    axC.set_xlabel("Paired post minus rest lead II Δ ECG age, years", fontsize=9.0, color=C_TEXT)
    axC.tick_params(axis="x", labelsize=8.4, colors=C_TEXT)
    axC.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        axC.spines[sp].set_visible(False)
    axC.text(9.3, 6.82, "Observed (95% bootstrap CI)", ha="right", va="top", fontsize=7.3, color=C_MUTED, style="italic")
    axC.text(9.3, 1.82, "PTB-XL lead II 4-model range", ha="right", va="top", fontsize=7.3, color=C_TEAL, style="italic")
    axC.text(7.5, 4.45, "78.6% rising\nP < 0.001", ha="center", va="top", fontsize=7.2, color=C_NAVY, linespacing=1.15)
    axC.text(-0.36, 1.05, "C", transform=axC.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
    axC.text(-0.27, 1.05, "USSTDB squats vs controls (n = 98 pairs)", transform=axC.transAxes, fontsize=9.6, weight="bold", color=C_TEXT, va="bottom")

    axD = fig.add_subplot(gs_bot[0, 1])
    axD.axvline(0.0, color=C_MUTED, lw=0.95, ls="--", zorder=1)
    axD.xaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    axD.set_axisbelow(True)
    seg_specs = [("Atrial / P–PR\n(−400 to −48 ms)", "Atrial_PR[-400,-48]", 5.8), ("QRS–ST\n(−48 to +156 ms)", "QRS_ST[-48,+156]", 4.2), ("T-wave & tail\n(+156 to +596 ms)", "T_and_Tail[+156,+596]", 2.6)]
    grp_styles = [("All-ECG (+5.61 y)", "II_all2", +0.34, C_ORANGE), ("4-model mean (+3.75 y)", "II_four", 0.0, C_NAVY), ("Healthy-only (+1.88 y)", "II_healthy2", -0.34, C_SKY)]
    for lbl, seg_key, y_ctr in seg_specs:
        for glbl, gkey, dy, col in grp_styles:
            v = b3[gkey]["shapley"][seg_key]
            yp, m, lo, hi = y_ctr + dy, v["mean"], v["lo"], v["hi"]
            axD.barh(yp, m, height=0.30, color=col, alpha=0.90, edgecolor="none", label=glbl if y_ctr == 5.8 else None, zorder=2)
            axD.errorbar(m, yp, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=C_TEXT, elinewidth=1.0, capsize=2.2, zorder=4)
            txt = f"{m:+.2f}".replace("-", "−")
            axD.text(hi + 0.14 if m >= 0 else lo - 0.14, yp, txt, ha="left" if m >= 0 else "right", va="center", fontsize=7.1, color=C_TEXT, weight="bold" if gkey == "II_four" else "normal")
    axD.axhline(1.78, color="#B0BEC5", lw=0.9, ls="--", zorder=1)
    axD.text(4.85, 1.65, "T-wave internal counterfactuals (4-model mean)", ha="right", va="top", fontsize=7.2, color=C_MUTED, style="italic")
    cf_specs = [("T-wave pure shift\n(QT −19.0 ms)", tcf["shift_only"]["II_four"], 0.92, C_TEAL), ("T-wave pure\namplitude drop", tcf["amp_only"]["II_four"], 0.05, C_AMBER)]
    for lbl, v, yp, col in cf_specs:
        m, lo, hi = v["mean"], v["lo"], v["hi"]
        axD.barh(yp, m, height=0.46, color=col, alpha=0.88, edgecolor="none", zorder=2)
        axD.errorbar(m, yp, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=C_TEXT, elinewidth=1.15, capsize=2.8, zorder=4)
        txt = f"{m:+.2f} y".replace("-", "−")
        axD.text(hi + 0.15 if m >= 0 else lo - 0.15, yp, txt, ha="left" if m >= 0 else "right", va="center", fontsize=7.8, weight="bold", color=col)
    axD.plot([-2.00, -2.00], [0.55, 1.30], color=C_TEAL, lw=1.2, ls=":", zorder=3)
    axD.text(-2.00, 1.34, "Synthetic JT (−2.00)", ha="center", va="bottom", fontsize=6.9, color=C_TEAL, weight="bold")
    axD.set_yticks([5.8, 4.2, 2.6, 0.92, 0.05])
    axD.set_yticklabels([x[0] for x in seg_specs] + [x[0] for x in cf_specs], fontsize=8.0, color=C_TEXT)
    axD.set_xlim(-3.7, 5.2)
    axD.set_ylim(-0.48, 6.75)
    axD.set_xlabel("Exact Shapley / counterfactual attribution, years (95% CI)", fontsize=8.9, color=C_TEXT)
    axD.tick_params(axis="x", labelsize=8.4, colors=C_TEXT)
    axD.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        axD.spines[sp].set_visible(False)
    axD.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=7.2, frameon=True, facecolor="white", edgecolor="#D5DCE4", handlelength=1.4, borderpad=0.38)
    axD.text(-0.34, 1.05, "D", transform=axD.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
    axD.text(-0.25, 1.05, "3-block Shapley & T-wave dissection", transform=axD.transAxes, fontsize=9.6, weight="bold", color=C_TEXT, va="bottom")

    stem = args.out_dir / "Figure_5"
    fig.savefig(f"{stem}.pdf", dpi=600)
    fig.savefig(f"{stem}.png", dpi=300)
    if args.tiff:
        fig.savefig(f"{stem}.tiff", dpi=600, facecolor="white")
        with Image.open(f"{stem}.tiff") as im:
            im.convert("RGB").save(f"{stem}.tiff", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(f"Figure 5 saved -> {stem}.pdf / .png (+ {csv_path.name})")


if __name__ == "__main__":
    main()
