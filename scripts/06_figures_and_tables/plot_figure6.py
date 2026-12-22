#!/usr/bin/env python3
"""Reproduce Main Figure 6: Pharmacological perturbations (dofetilide divergence & paired late-sodium T-wave dissection).

Panels:
  A & B: Peak placebo-corrected ΔΔ AI-ECG age during single-agent dofetilide in ECGRDVQ
         (2.5 h, n = 22, A) and ECGDMMLD (13.0 h, n = 20, B), comparing observed public
         12-lead shifts, baseline synthetic JT expectations, and single-lead SB8 means.
  C: Baseline-adjusted 6-segment exact Shapley attribution for SB8 at 13.0 h in ECGDMMLD
     comparing mexiletine + dofetilide (n = 19, total +5.11 y) and lidocaine + dofetilide
     (n = 18, total +4.39 y) against single-agent dofetilide.
  D: Paired amplitude-matched group-mean lead V5 beat overlays comparing each combination
     arm against its own paired placebo at 13.0 h (mexiletine, n = 19; lidocaine, n = 18),
     paired with 3-factor T-wave counterfactual bars (+156 to +428 ms).

Inputs (from RESULTS_ROOT/):
  - invivo/invivo_recompute.json
  - invivo/ecgrdvq_synth_x2.json
  - invivo/ecgdmmld_results.json
  - dissection/segment_swap_results.json
  - dissection/mechanism_deepdive.json
  - figure_inputs/fig6d_mean_beats.npz

Outputs (under OUTPUTS_ROOT/figures/Figure_6/):
  - Figure_6.pdf, Figure_6.png (plus Figure_6.tiff with --tiff), Figure_6_source_data.csv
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
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument(
        "--beats-npz",
        type=Path,
        default=None,
        help="Optional explicit path to amplitude-matched fig6d_mean_beats.npz (e.g., from Stage 05).",
    )
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Figure_6")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inv = json.loads((args.results_root / "invivo/invivo_recompute.json").read_text(encoding="utf-8"))
    rd_syn = json.loads((args.results_root / "invivo/ecgrdvq_synth_x2.json").read_text(encoding="utf-8"))
    dmm_res = json.loads((args.results_root / "invivo/ecgdmmld_results.json").read_text(encoding="utf-8"))
    swap = json.loads((args.results_root / "dissection/segment_swap_results.json").read_text(encoding="utf-8"))
    deep = json.loads((args.results_root / "dissection/mechanism_deepdive.json").read_text(encoding="utf-8"))
    beats_path = args.beats_npz if args.beats_npz is not None else (args.results_root / "figure_inputs/fig6d_mean_beats.npz")
    beats = np.load(beats_path)

    rd_lima = inv["dofetilide_peak"]["ECGRDVQ"]["models"]["Lima"]
    rd_sb8 = inv["dofetilide_peak"]["ECGRDVQ"]["models"]["SB8"]
    rd_syn_val = rd_syn["dofetilide_ratio"]["Lima"]["JT"]["edit"]
    rd_obs_m_syn = rd_syn["dofetilide_ratio"]["Lima"]["JT"]["observed_minus_synthetic"]

    dm_lima = inv["dofetilide_peak"]["ECGDMMLD"]["models"]["Lima"]
    dm_sb8 = inv["dofetilide_peak"]["ECGDMMLD"]["models"]["SB8"]
    dm_syn_val = dmm_res["P1_single_agent"]["dofetilide_13h"]["lima_vs_synth_JT_interp"]["syn_mean"]
    dm_obs_m_syn = dmm_res["P1_single_agent"]["dofetilide_13h"]["lima_vs_synth_JT_interp"]["obs_minus_syn"]

    sh_mex = swap["ecgdmmld"]["baseline_adjusted_13h"]["Mexiletine_combo_minus_Dof_alone"]["SB8"]
    sh_lid = swap["ecgdmmld"]["baseline_adjusted_13h"]["Lidocaine_combo_minus_Dof_alone"]["SB8"]
    cf_mex = deep["ecgdmmld_twave_deepdive"]["MexiCombo_vs_Placebo_13h"]
    cf_lid = deep["ecgdmmld_twave_deepdive"]["LidoCombo_vs_Placebo_13h"]

    csv_path = args.out_dir / "Figure_6_source_data.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "arm_or_trial", "metric", "n", "mean", "ci95_lo", "ci95_hi", "note"])
        w.writerow(["A_ECGRDVQ_2.5h", "Dofetilide", "Lima_observed", rd_lima["n"], f"{rd_lima['mean']:.4f}", f"{rd_lima['lo']:.4f}", f"{rd_lima['hi']:.4f}", "dd_JT=+78.4ms"])
        w.writerow(["A_ECGRDVQ_2.5h", "Dofetilide", "Lima_synthetic_JT", rd_lima["n"], f"{rd_syn_val:.4f}", "", "", f"obs-syn={rd_obs_m_syn['mean']:.4f}"])
        w.writerow(["A_ECGRDVQ_2.5h", "Dofetilide", "SB8_observed", rd_sb8["n"], f"{rd_sb8['mean']:.4f}", f"{rd_sb8['lo']:.4f}", f"{rd_sb8['hi']:.4f}", "8-group mean"])
        w.writerow(["B_ECGDMMLD_13.0h", "Dofetilide", "Lima_observed", dm_lima["n"], f"{dm_lima['mean']:.4f}", f"{dm_lima['lo']:.4f}", f"{dm_lima['hi']:.4f}", "dd_JT=+40.8ms"])
        w.writerow(["B_ECGDMMLD_13.0h", "Dofetilide", "Lima_synthetic_JT", dm_lima["n"], f"{dm_syn_val:.4f}", "", "", f"obs-syn={dm_obs_m_syn['mean']:.4f}; Holm P=0.00022"])
        w.writerow(["B_ECGDMMLD_13.0h", "Dofetilide", "SB8_observed", dm_sb8["n"], f"{dm_sb8['mean']:.4f}", f"{dm_sb8['lo']:.4f}", f"{dm_sb8['hi']:.4f}", "Holm P=0.0277"])
        for arm_lbl, sh in [("Mexi+Dof - Dof", sh_mex), ("Lido+Dof - Dof", sh_lid)]:
            for seg in ["Left_tail", "P_PR", "QRS", "ST_earlyT", "T_wave", "Right_tail"]:
                v = sh["shapley"][seg]
                w.writerow(["C_6seg_Shapley_13h", arm_lbl, seg, v["n"], f"{v['mean']:.4f}", f"{v['lo']:.4f}", f"{v['hi']:.4f}", f"total={sh['total']['mean']:.4f}"])
        for arm_lbl, cf in [("Mexi+Dof vs Placebo", cf_mex), ("Lido+Dof vs Placebo", cf_lid)]:
            for k in ["full_T", "amp_only", "shift_only", "shape_time_no_amp"]:
                v = cf[k]["SB8"]
                w.writerow(["D_Twave_CF_13h", arm_lbl, k, v["n"], f"{v['mean']:.4f}", f"{v['lo']:.4f}", f"{v['hi']:.4f}", ""])
        # Paired amplitude-matched lead V5 waveform differences (each arm vs its own paired placebo)
        t_raw = beats["t_ms"].astype(float)
        m_up_raw = (t_raw >= 164.0) & (t_raw <= 260.0)
        i_304 = int(np.argmin(np.abs(t_raw - 304.0)))
        for arm_lbl, pl_k, cb_k, n_arm in [
            ("Mexi+Dof vs own placebo (V5)", "Mexi_pl_v5", "Mexi_cb_v5", 19),
            ("Lido+Dof vs own placebo (V5)", "Lido_pl_v5", "Lido_cb_v5", 18),
        ]:
            diff_v5 = beats[cb_k] - beats[pl_k]
            i_up = int(np.where(m_up_raw)[0][np.argmax(diff_v5[m_up_raw])])
            w.writerow(["D_Paired_V5_13h", arm_lbl, "max_upslope_diff_mV", n_arm, f"{diff_v5[i_up]:.6f}", "", "", f"t={t_raw[i_up]:.1f}ms (164-260ms)"])
            w.writerow(["D_Paired_V5_13h", arm_lbl, "downslope_304ms_diff_mV", n_arm, f"{diff_v5[i_304]:.6f}", "", "", f"t={t_raw[i_304]:.1f}ms"])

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

    C_TEXT, C_MUTED, C_NAVY, C_BLUE = "#1C2833", "#566573", "#1B4F72", "#2E86C1"
    C_ORANGE, C_TEAL, C_GRID, C_T_BG = "#D35400", "#247A6B", "#ECEFF1", "#FEF5EC"

    fig = plt.figure(figsize=(11.8, 10.6), facecolor="white")
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.075, right=0.975, top=0.935, bottom=0.665, wspace=0.22)
    gs_c = gridspec.GridSpec(1, 1, figure=fig, left=0.135, right=0.470, top=0.555, bottom=0.070)
    gs_d = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.0], left=0.555, right=0.975, top=0.535, bottom=0.070, hspace=0.44)

    ab_specs = [
        ("A", "ECGRDVQ dofetilide peak (2.5 h, n = 22; ΔΔ JT +78.4 ms)", rd_lima, rd_syn_val, rd_sb8, f"Obs − Syn: {rd_obs_m_syn['mean']:+.2f} y\n(ratio 0.35; P < 0.001)", None),
        ("B", "ECGDMMLD dofetilide peak (13.0 h, n = 20; ΔΔ JT +40.8 ms)", dm_lima, dm_syn_val, dm_sb8, f"Obs − Syn: {dm_obs_m_syn['mean']:+.2f} y\n(Holm P = 0.0002)", "12-lead vs SB8: −3.72 y (Holm P = 0.001)"),
    ]
    for col_i, (letter, title, lima_d, syn_m, sb8_d, note_syn, note_div) in enumerate(ab_specs):
        ax = fig.add_subplot(gs_top[0, col_i])
        ax.axhline(0.0, color=C_MUTED, lw=0.9, ls="--", zorder=1)
        ax.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        xs = np.array([0, 1, 2])
        vals = [lima_d["mean"], syn_m, sb8_d["mean"]]
        ax.bar(xs[0], vals[0], width=0.54, color=C_NAVY, alpha=0.90, zorder=2)
        ax.errorbar(xs[0], vals[0], yerr=[[vals[0] - lima_d["lo"]], [lima_d["hi"] - vals[0]]], fmt="none", ecolor=C_TEXT, elinewidth=1.3, capsize=4, zorder=4)
        ax.bar(xs[1], vals[1], width=0.54, facecolor="white", edgecolor=C_TEAL, lw=1.6, hatch="///", zorder=2)
        ax.bar(xs[2], vals[2], width=0.54, color=C_ORANGE, alpha=0.88, zorder=2)
        ax.errorbar(xs[2], vals[2], yerr=[[vals[2] - sb8_d["lo"]], [sb8_d["hi"] - vals[2]]], fmt="none", ecolor=C_TEXT, elinewidth=1.3, capsize=4, zorder=4)
        for xi, v, hi_e, lo_e, col in [(0, vals[0], lima_d["hi"], lima_d["lo"], C_NAVY), (1, vals[1], vals[1], vals[1], C_TEAL), (2, vals[2], sb8_d["hi"], sb8_d["lo"], C_ORANGE)]:
            txt = f"{v:+.2f} y".replace("-", "−")
            ax.text(xi, hi_e + 0.35 if v >= 0 else lo_e - 0.40, txt, ha="center", va="bottom" if v >= 0 else "top", fontsize=8.4, weight="bold", color=col)
        box_txt = note_syn.replace("-", "−") + ("\n" + note_div.replace("-", "−") if note_div else "")
        ax.text(0.03, 0.96, box_txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=C_TEXT, linespacing=1.3, bbox=dict(boxstyle="round,pad=0.35", fc="#FAFBFD", ec="#CBD5E0", lw=0.8))
        ax.set_xticks(xs)
        ax.set_xticklabels(["Public 12-lead\n(observed)", "Public 12-lead\n(synthetic JT exp.)", "Single-lead SB8\n(observed)"], fontsize=8.3, color=C_TEXT)
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(-3.8, 12.8)
        ax.set_yticks([-3, 0, 3, 6, 9, 12])
        if col_i == 0:
            ax.set_ylabel("Placebo-corrected ΔΔ ECG age, years", fontsize=9.1, color=C_TEXT)
        ax.tick_params(labelsize=8.4, colors=C_TEXT)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(-0.12 if col_i == 0 else -0.09, 1.055, letter, transform=ax.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
        ax.text(-0.04 if col_i == 0 else -0.01, 1.055, title, transform=ax.transAxes, fontsize=9.3, weight="bold", color=C_TEXT, va="bottom")

    axC = fig.add_subplot(gs_c[0, 0])
    segs = [("Left tail\n(−400 to −220 ms)", "Left_tail"), ("P–PR\n(−220 to −48 ms)", "P_PR"), ("QRS\n(−48 to +52 ms)", "QRS"), ("ST–early T\n(+52 to +156 ms)", "ST_earlyT"), ("T wave\n(+156 to +428 ms)", "T_wave"), ("Right tail\n(+428 to +596 ms)", "Right_tail")]
    y_idx = np.arange(len(segs))[::-1]
    axC.axhspan(0.55, 1.45, color=C_T_BG, zorder=0)
    axC.axvline(0.0, color=C_MUTED, lw=0.95, ls="--", zorder=1)
    axC.xaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    axC.set_axisbelow(True)
    bh = 0.34
    for yi, (lbl, sk) in zip(y_idx, segs):
        vm, vl = sh_mex["shapley"][sk], sh_lid["shapley"][sk]
        axC.barh(yi + bh / 2, vm["mean"], height=bh, color=C_ORANGE, alpha=0.90, label="Mexiletine + Dof − Dof (n = 19; total +5.11 y)" if sk == "Left_tail" else None, zorder=2)
        axC.errorbar(vm["mean"], yi + bh / 2, xerr=[[vm["mean"] - vm["lo"]], [vm["hi"] - vm["mean"]]], fmt="none", ecolor=C_TEXT, elinewidth=1.05, capsize=2.4, zorder=4)
        axC.barh(yi - bh / 2, vl["mean"], height=bh, color=C_BLUE, alpha=0.88, label="Lidocaine + Dof − Dof (n = 18; total +4.39 y)" if sk == "Left_tail" else None, zorder=2)
        axC.errorbar(vl["mean"], yi - bh / 2, xerr=[[vl["mean"] - vl["lo"]], [vl["hi"] - vl["mean"]]], fmt="none", ecolor=C_TEXT, elinewidth=1.05, capsize=2.4, zorder=4)
        for off, v, col, pct in [(+bh / 2, vm, C_ORANGE, " (73%)" if sk == "T_wave" else ""), (-bh / 2, vl, C_BLUE, " (76%)" if sk == "T_wave" else "")]:
            m, lo, hi = v["mean"], v["lo"], v["hi"]
            txt = f"{m:+.2f}{pct}".replace("-", "−")
            axC.text(hi + 0.14 if m >= 0 else lo - 0.14, yi + off, txt, ha="left" if m >= 0 else "right", va="center", fontsize=7.5 if sk == "T_wave" else 7.1, color=col if sk == "T_wave" else C_TEXT, weight="bold" if sk == "T_wave" else "normal")
    axC.text(0.97, 0.52, "In the same T-wave segment:\nQT-control shortened by\n−23.3 ms (Mexi) & −20.0 ms (Lido)\n(98%–100% of total QT shift)", transform=axC.transAxes, ha="right", va="center", fontsize=7.4, color=C_NAVY, linespacing=1.3, bbox=dict(boxstyle="round,pad=0.38", fc="#EFF6FB", ec="#8FB4D4", lw=0.85))
    axC.set_yticks(y_idx)
    axC.set_yticklabels([x[0] for x in segs], fontsize=8.0, color=C_TEXT)
    axC.set_xlim(-2.6, 7.2)
    axC.set_ylim(-0.6, 6.25)
    axC.set_xlabel("SB8 6-segment exact Shapley attribution, years (95% CI)", fontsize=8.9, color=C_TEXT)
    axC.tick_params(axis="x", labelsize=8.4, colors=C_TEXT)
    axC.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        axC.spines[sp].set_visible(False)
    axC.legend(loc="upper right", bbox_to_anchor=(0.99, 0.995), fontsize=7.2, frameon=True, facecolor="white", edgecolor="#D5DCE4", handlelength=1.4, borderpad=0.35)
    axC.text(-0.34, 1.04, "C", transform=axC.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
    axC.text(-0.24, 1.04, "6-segment exact Shapley (13.0 h, Combo − Dof)", transform=axC.transAxes, fontsize=9.4, weight="bold", color=C_TEXT, va="bottom")

    # ---- Panel D-top: Paired amplitude-matched lead V5 overlays (each arm vs own placebo) ----
    gs_d1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_d[0, 0], wspace=0.10)
    axD1_L = fig.add_subplot(gs_d1[0, 0])
    axD1_R = fig.add_subplot(gs_d1[0, 1], sharey=axD1_L)

    T = beats["t_ms"].astype(float)
    x0, x1 = 120.0, 385.0
    tt = np.linspace(x0, x1, 600)
    m_tw = (tt >= 164.0) & (tt <= 340.0)

    paired_specs = [
        (
            axD1_L,
            "Mexi + Dof vs own placebo (n = 19)",
            "Mexi_pl_v5",
            "Mexi_cb_v5",
            C_ORANGE,
            "Mexi + Dof",
            212.0,
            "Upslope\n+0.049 mV\n(212 ms)",
            (126, 0.365),
            304.0,
            "Downslope\n−0.003 mV\n(304 ms)",
            (381, 0.175),
            True,
        ),
        (
            axD1_R,
            "Lido + Dof vs own placebo (n = 18)",
            "Lido_pl_v5",
            "Lido_cb_v5",
            C_BLUE,
            "Lido + Dof",
            216.0,
            "Upslope\n+0.027 mV\n(216 ms)",
            (126, 0.365),
            304.0,
            "Downslope\n+0.036 mV\n(304 ms)",
            (381, 0.175),
            False,
        ),
    ]

    for (
        ax_p, sub_title, pl_k, cb_k, col, cb_lbl,
        t_up, txt_up, xy_up_txt,
        t_dn, txt_dn, xy_dn_txt,
        is_left,
    ) in paired_specs:
        cs_pl = CubicSpline(T, beats[pl_k])
        cs_cb = CubicSpline(T, beats[cb_k])
        y_pl = cs_pl(tt)
        y_cb = cs_cb(tt)

        ax_p.fill_between(tt[m_tw], y_pl[m_tw], y_cb[m_tw], color=col, alpha=0.22, lw=0, zorder=1)
        ax_p.plot(tt, y_pl, color=C_TEXT, lw=1.55, ls="--", zorder=3, label="Own placebo")
        ax_p.plot(tt, y_cb, color=col, lw=1.85, zorder=4, label=f"{cb_lbl} (amp-matched)")

        y_pl_u, y_cb_u = float(cs_pl(t_up)), float(cs_cb(t_up))
        ax_p.annotate(
            "", xy=(t_up, y_cb_u), xytext=(t_up, y_pl_u),
            arrowprops=dict(arrowstyle="<|-|>", color=col, lw=1.0, mutation_scale=6.5, shrinkA=0, shrinkB=0),
            zorder=5,
        )
        ax_p.annotate(
            txt_up,
            xy=(t_up - 2, 0.5 * (y_pl_u + y_cb_u)),
            xytext=xy_up_txt,
            ha="left", va="top", fontsize=6.7, weight="bold", color=col, linespacing=1.15,
            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.75, connectionstyle="arc3,rad=0.14"),
        )

        y_pl_d, y_cb_d = float(cs_pl(t_dn)), float(cs_cb(t_dn))
        if abs(y_cb_d - y_pl_d) >= 0.015:
            ax_p.annotate(
                "", xy=(t_dn, y_cb_d), xytext=(t_dn, y_pl_d),
                arrowprops=dict(arrowstyle="<|-|>", color=col, lw=1.0, mutation_scale=6.5, shrinkA=0, shrinkB=0),
                zorder=5,
            )
            dn_color, dn_weight = col, "bold"
        else:
            ax_p.plot([t_dn], [0.5 * (y_pl_d + y_cb_d)], marker="o", ms=3.0, color=C_MUTED, zorder=5)
            dn_color, dn_weight = C_MUTED, "normal"

        ax_p.annotate(
            txt_dn,
            xy=(t_dn + 2, 0.5 * (y_pl_d + y_cb_d)),
            xytext=xy_dn_txt,
            ha="right", va="center", fontsize=6.6, weight=dn_weight, color=dn_color, linespacing=1.15,
            arrowprops=dict(arrowstyle="-|>", color=dn_color, lw=0.75, connectionstyle="arc3,rad=-0.12"),
        )

        ax_p.set_title(sub_title, fontsize=7.6, weight="bold", color=C_TEXT, pad=4)
        ax_p.set_xlim(x0, x1)
        ax_p.set_ylim(-0.06, 0.43)
        ax_p.set_xticks([150, 225, 300, 375])
        ax_p.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax_p.set_xlabel("Time from R peak, ms", fontsize=8.0, color=C_TEXT)
        if is_left:
            ax_p.set_ylabel("Lead V5 amplitude, mV", fontsize=8.4, color=C_TEXT)
        else:
            ax_p.tick_params(labelleft=False)
        ax_p.tick_params(labelsize=7.7, colors=C_TEXT)
        ax_p.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
        for sp in ("top", "right"):
            ax_p.spines[sp].set_visible(False)
        ax_p.legend(
            loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=6.0, frameon=True,
            facecolor="white", edgecolor="#D5DCE4", handlelength=1.35, borderpad=0.25, labelspacing=0.2,
        )

    axD1_L.text(-0.27, 1.21, "D", transform=axD1_L.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
    axD1_L.text(-0.10, 1.21, "Paired amplitude-matched V5 beats & 3-factor dissection",
                transform=axD1_L.transAxes, fontsize=9.2, weight="bold", color=C_TEXT, va="bottom")

    axD2 = fig.add_subplot(gs_d[1, 0])
    cf_rows = [("Intact T wave\n(+156 to +428 ms)", "full_T"), ("Pure amplitude\nlowering", "amp_only"), ("Pure temporal\nshifting", "shift_only"), ("Amp-matched swap\n(shape + timing)", "shape_time_no_amp")]
    y_cf = np.arange(len(cf_rows))[::-1]
    axD2.axhspan(-0.45, 0.45, color=C_T_BG, zorder=0)
    axD2.axvline(0.0, color=C_MUTED, lw=0.9, ls="--", zorder=1)
    axD2.xaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    axD2.set_axisbelow(True)
    bh2 = 0.34
    for yi, (lbl, ck) in zip(y_cf, cf_rows):
        vm, vl = cf_mex[ck]["SB8"], cf_lid[ck]["SB8"]
        axD2.barh(yi + bh2 / 2, vm["mean"], height=bh2, color=C_ORANGE, alpha=0.92, label="Mexi + Dof vs placebo" if ck == "full_T" else None, zorder=2)
        axD2.errorbar(vm["mean"], yi + bh2 / 2, xerr=[[vm["mean"] - vm["lo"]], [vm["hi"] - vm["mean"]]], fmt="none", ecolor=C_TEXT, elinewidth=1.0, capsize=2.2, zorder=4)
        axD2.barh(yi - bh2 / 2, vl["mean"], height=bh2, color=C_BLUE, alpha=0.88, label="Lido + Dof vs placebo" if ck == "full_T" else None, zorder=2)
        axD2.errorbar(vl["mean"], yi - bh2 / 2, xerr=[[vl["mean"] - vl["lo"]], [vl["hi"] - vl["mean"]]], fmt="none", ecolor=C_TEXT, elinewidth=1.0, capsize=2.2, zorder=4)
        for off, v, col in [(+bh2 / 2, vm, C_ORANGE), (-bh2 / 2, vl, C_BLUE)]:
            m, lo, hi = v["mean"], v["lo"], v["hi"]
            txt = f"{m:+.2f} y".replace("-", "−")
            axD2.text(hi + 0.16 if m >= 0 else lo - 0.16, yi + off, txt, ha="left" if m >= 0 else "right", va="center", fontsize=7.6 if ck == "shape_time_no_amp" else 7.0, color=col if ck == "shape_time_no_amp" else C_TEXT, weight="bold" if ck == "shape_time_no_amp" else "normal")
    axD2.set_yticks(y_cf)
    axD2.set_yticklabels([x[0] for x in cf_rows], fontsize=7.8, color=C_TEXT)
    axD2.set_xlim(-2.2, 10.2)
    axD2.set_ylim(-0.55, 3.55)
    axD2.set_xlabel("SB8 T-wave counterfactual Δ ECG age vs placebo, years (95% CI)", fontsize=8.6, color=C_TEXT)
    axD2.tick_params(axis="x", labelsize=8.1, colors=C_TEXT)
    axD2.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        axD2.spines[sp].set_visible(False)
    axD2.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=7.0, frameon=True, facecolor="white", edgecolor="#D5DCE4", handlelength=1.4, borderpad=0.32)

    stem = args.out_dir / "Figure_6"
    fig.savefig(f"{stem}.pdf", dpi=600)
    fig.savefig(f"{stem}.png", dpi=300)
    if args.tiff:
        fig.savefig(f"{stem}.tiff", dpi=600, facecolor="white")
        with Image.open(f"{stem}.tiff") as im:
            im.convert("RGB").save(f"{stem}.tiff", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(f"Figure 6 saved -> {stem}.pdf / .png (+ {csv_path.name})")


if __name__ == "__main__":
    main()
