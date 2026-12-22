#!/usr/bin/env python3
"""Reproduce Graphic Abstract directly from sanitized aggregate summaries and mean beat overlays.

Inputs (from RESULTS_ROOT/):
  - figure_inputs/fig1_beat_II.{npz,json}
  - figure_inputs/fig6d_mean_beats.npz
  - invivo/invivo_recompute.json

Outputs (under OUTPUTS_ROOT/figures/Graphic_Abstract/):
  - Graphic_Abstract.pdf, Graphic_Abstract.png (plus Graphic_Abstract.tiff with --tiff)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT


def _placebo_own_curve(pl_block: dict) -> tuple[np.ndarray, np.ndarray]:
    hs, ys = [-0.5], [0.0]
    for k in sorted(pl_block["curve"].keys(), key=float):
        hs.append(float(k))
        ys.append(float(pl_block["curve"][k]["own"]["mean"]))
    return np.asarray(hs), np.asarray(ys)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Graphic_Abstract")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig_in = args.results_root / "figure_inputs"
    z1 = np.load(fig_in / "fig1_beat_II.npz")
    rep1 = json.loads((fig_in / "fig1_beat_II.json").read_text(encoding="utf-8"))
    b6 = np.load(fig_in / "fig6d_mean_beats.npz")
    inv = json.loads((args.results_root / "invivo/invivo_recompute.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    C_TEXT, C_MUTED, C_NAVY, C_BLUE = "#1C2833", "#566573", "#1B4F72", "#2166AC"
    C_ORANGE, C_RED, C_TEAL = "#D35400", "#B2182B", "#247A6B"
    C_DIV, C_SUBDIV, C_AXIS = "#DCE3EA", "#EEF2F6", "#85929E"

    W_IN, H_IN = 11.6, 5.45
    fig = plt.figure(figsize=(W_IN, H_IN), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 96.2, "Not a Static Clock: State Dependence and Counterfactual Dissection of AI-ECG Age", ha="center", va="center", fontsize=12.4, weight="bold", color=C_TEXT)
    for x_div in (33.33, 66.67):
        ax.plot([x_div, x_div], [13.5, 82.8], color=C_DIV, lw=0.85)
        ax.add_patch(FancyArrowPatch((x_div - 1.15, 86.8), (x_div + 1.15, 86.8), arrowstyle="-|>", mutation_scale=10, lw=1.25, color="#7F8C8D", shrinkA=0, shrinkB=0, zorder=5))

    cols = [
        (2.2, 29.0, "1", "Local Dissection Benchmark", C_NAVY),
        (35.5, 29.0, "2", "Physiological Perturbations", C_TEAL),
        (68.8, 29.0, "3", "Pharmacological Perturbations", C_ORANGE),
    ]
    for x0, w, num, title, accent in cols:
        ax.add_patch(Rectangle((x0, 90.2), w, 0.72, fc=accent, ec="none"))
        cx, cy = x0 + 1.45, 86.8
        ax.add_patch(Ellipse((cx, cy), width=2.2, height=2.2 * (W_IN / H_IN), fc=accent, ec="none", zorder=4))
        ax.text(cx, cy - 0.1, num, ha="center", va="center", fontsize=8.3, weight="bold", color="white", zorder=5)
        ax.text(x0 + 3.45, cy, title, ha="left", va="center", fontsize=9.5, weight="bold", color=C_TEXT)
        ax.plot([x0, x0 + w], [50.2, 50.2], color=C_SUBDIV, lw=0.8)

    # Col 1
    ax.text(16.7, 81.8, "Millisecond T-wave upslope editing", ha="center", va="top", fontsize=8.2, weight="bold", color=C_TEXT)
    ax1a = fig.add_axes([0.036, 0.548, 0.264, 0.236])
    t1, b1, g1 = z1["t_ms"].astype(float), z1["base"].astype(float), z1["grid"].astype(float)
    ton1, toff1 = rep1["fiducials_ms"]["Ton"], rep1["fiducials_ms"]["Toff"]
    tpk1, h1 = rep1["t_line"]["tpk"], rep1["t_line"]["h1"]
    tt1 = np.linspace(ton1 - 22, toff1 + 20, 400)
    k07 = int(np.flatnonzero(np.isclose(g1, 0.70))[0])
    k13 = int(np.flatnonzero(np.isclose(g1, 1.30))[0])
    ax1a.plot(tt1, CubicSpline(t1, z1["EB"][k07])(tt1), color=C_BLUE, lw=1.6, label="0.70×")
    ax1a.plot(tt1, CubicSpline(t1, b1)(tt1), color=C_TEXT, lw=1.8, label="Original")
    ax1a.plot(tt1, CubicSpline(t1, z1["EB"][k13])(tt1), color=C_RED, lw=1.7, label="1.30×")
    ax1a.annotate("", xy=(h1, 0.13), xytext=(tpk1, 0.13), arrowprops=dict(arrowstyle="<|-|>", color=C_ORANGE, lw=1.15, mutation_scale=7.5))
    ax1a.text((h1 + tpk1) / 2, 0.055, "Upslope\nhalf-width", ha="center", va="top", fontsize=6.8, color=C_ORANGE, weight="bold", linespacing=1.12)
    ax1a.set_xlim(ton1 - 22, toff1 + 20)
    ax1a.set_ylim(-0.11, 0.34)
    ax1a.set_xticks([])
    ax1a.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax1a.spines[sp].set_visible(False)
    ax1a.legend(loc="upper left", fontsize=6.8, frameon=False, handlelength=1.3, labelspacing=0.25)
    ax.text(16.7, 52.0, "PTB-XL & Chapman · 24 single-lead + 12-lead Lima", ha="center", va="bottom", fontsize=6.6, color=C_MUTED)

    ax.text(16.7, 48.0, "Calibrated linear age scale (yr / 10 ms)", ha="center", va="top", fontsize=8.2, weight="bold", color=C_TEXT)
    ax1b = fig.add_axes([0.132, 0.245, 0.165, 0.185])
    ax1b.barh([1, 0], [2.51, 0.97], height=0.50, color=[C_NAVY, C_TEAL], alpha=0.92)
    ax1b.text(2.60, 1, "~2.5 y", va="center", ha="left", fontsize=8.0, weight="bold", color=C_NAVY)
    ax1b.text(1.06, 0, "~1.0 y", va="center", ha="left", fontsize=8.0, weight="bold", color=C_TEAL)
    ax1b.set_yticks([1, 0])
    ax1b.set_yticklabels(["Upslope\nhalf-width", "Uniform JT\nstretching"], fontsize=7.5, color=C_TEXT)
    ax1b.set_xlim(0, 3.65)
    ax1b.set_xticks([0, 1, 2, 3])
    ax1b.tick_params(axis="x", labelsize=7.2, colors=C_MUTED)
    ax1b.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax1b.spines[sp].set_visible(False)
    ax1b.spines["bottom"].set_color(C_AXIS)
    ax1b.spines["left"].set_color(C_AXIS)
    ax.text(16.7, 16.5, "4-ms upslope shift → ~1 y (Holm $P$ < 0.001)", ha="center", va="center", fontsize=7.4, weight="bold", color=C_NAVY)

    # Col 2
    ax.text(50.0, 81.8, "Drug-free afternoon placebo drift (12-lead)", ha="center", va="top", fontsize=8.2, weight="bold", color=C_TEXT)
    ax2a = fig.add_axes([0.388, 0.562, 0.245, 0.215])
    hr, yr = _placebo_own_curve(inv["placebo"]["ECGRDVQ"]["pred_Lima"])
    hd, yd = _placebo_own_curve(inv["placebo"]["ECGDMMLD"]["pred_Lima"])
    ax2a.axvspan(6.0, 7.0, color="#EDF4FA", zorder=0)
    ax2a.axhline(0, color="#95A5A6", lw=0.75, ls=":")
    ax2a.plot(hr, yr, color=C_NAVY, lw=1.7, marker="o", ms=2.7, label="ECGRDVQ (−3.26 y)")
    ax2a.plot(hd, yd, color=C_ORANGE, lw=1.5, ls="--", marker="s", ms=2.5, label="ECGDMMLD (−1.64 y)")
    ax2a.set_xlim(-1, 25)
    ax2a.set_ylim(-4.1, 1.8)
    ax2a.set_xticks([0, 6, 12, 24])
    ax2a.set_xticklabels(["0", "6 h", "12", "24 h"], fontsize=7.0, color=C_MUTED)
    ax2a.set_yticks([-3, 0])
    ax2a.set_yticklabels(["−3", "0"], fontsize=7.0, color=C_MUTED)
    ax2a.set_ylabel("Δ Age, y", fontsize=7.1, color=C_MUTED, labelpad=1.5)
    for sp in ("top", "right"):
        ax2a.spines[sp].set_visible(False)
    ax2a.spines["bottom"].set_color(C_AXIS)
    ax2a.spines["left"].set_color(C_AXIS)
    ax2a.legend(loc="lower right", fontsize=6.5, frameon=False, handlelength=1.45, labelspacing=0.22)

    ax.text(50.0, 48.0, "Acute squats (USSTDB, 98 pairs): 3-block Shapley", ha="center", va="top", fontsize=8.2, weight="bold", color=C_TEXT)
    ax2b = fig.add_axes([0.432, 0.245, 0.198, 0.192])
    ax2b.axvline(0, color="#7F8C8D", lw=0.8, ls="--")
    ax2b.barh([2, 1, 0], [2.34, 2.46, -1.06], height=0.54, color=[C_ORANGE, C_ORANGE, C_TEAL], alpha=0.90)
    ax2b.text(2.44, 2, "+2.34 y", va="center", ha="left", fontsize=7.4, weight="bold", color=C_ORANGE)
    ax2b.text(2.56, 1, "+2.46 y", va="center", ha="left", fontsize=7.4, weight="bold", color=C_ORANGE)
    ax2b.text(-1.16, 0, "−1.06 y", va="center", ha="right", fontsize=7.4, weight="bold", color=C_TEAL)
    ax2b.set_yticks([2, 1, 0])
    ax2b.set_yticklabels(["P–PR", "QRS–ST", "T wave"], fontsize=7.6, color=C_TEXT)
    ax2b.set_xlim(-2.5, 3.95)
    ax2b.set_xticks([-2, 0, 2])
    ax2b.tick_params(axis="x", labelsize=7.1, colors=C_MUTED)
    ax2b.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax2b.spines[sp].set_visible(False)
    ax2b.spines["bottom"].set_color(C_AXIS)
    ax2b.spines["left"].set_color(C_AXIS)
    ax.text(50.0, 16.5, "Pre-T stress overrides T wave (+5.61 all vs +1.88 y healthy)", ha="center", va="center", fontsize=7.2, weight="bold", color=C_TEAL)

    # Col 3
    ax.text(83.3, 81.8, "Late-sodium + dofetilide: amp-matched V5 T wave", ha="center", va="top", fontsize=8.2, weight="bold", color=C_TEXT)
    ax3a = fig.add_axes([0.704, 0.558, 0.262, 0.220])
    T6 = b6["t_ms"].astype(float)
    tt6 = np.linspace(135, 365, 400)
    pl_v5, mx_v5 = CubicSpline(T6, b6["Mexi_pl_v5"])(tt6), CubicSpline(T6, b6["Mexi_cb_v5"])(tt6)
    m_b = (tt6 >= 164) & (tt6 <= 260)
    ax3a.fill_between(tt6[m_b], pl_v5[m_b], mx_v5[m_b], color=C_ORANGE, alpha=0.28, lw=0)
    ax3a.plot(tt6, pl_v5, color=C_TEXT, lw=1.7, label="Placebo 13.0 h")
    ax3a.plot(tt6, mx_v5, color=C_ORANGE, lw=1.8, label="Mexi + Dof (amp-matched)")
    ax3a.annotate("+0.049 mV\nupslope bulge", xy=(212, 0.205), xytext=(138, 0.305), fontsize=6.9, weight="bold", color=C_ORANGE, linespacing=1.12, arrowprops=dict(arrowstyle="-|>", color=C_ORANGE, lw=0.85))
    ax3a.set_xlim(135, 395)
    ax3a.set_ylim(-0.05, 0.43)
    ax3a.set_xticks([])
    ax3a.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax3a.spines[sp].set_visible(False)
    ax3a.legend(loc="upper right", fontsize=6.4, frameon=False, handlelength=1.25, labelspacing=0.22)
    ax.text(83.3, 52.0, "vs Dof: JT −28 to −31 ms, SB8 +4.39 to +5.11 y (73%–76% in T)", ha="center", va="bottom", fontsize=6.4, color=C_MUTED)

    ax.text(83.3, 48.0, "T-wave internal counterfactuals (vs placebo)", ha="center", va="top", fontsize=8.2, weight="bold", color=C_TEXT)
    ax3b = fig.add_axes([0.785, 0.245, 0.178, 0.192])
    ax3b.axvline(0, color="#7F8C8D", lw=0.8, ls="--")
    ax3b.barh([2, 1, 0], [0.55, 0.02, 5.82], height=0.54, color=["#95A5A6", "#95A5A6", C_ORANGE], alpha=0.92)
    ax3b.text(0.75, 2, "+0.50–0.59", va="center", ha="left", fontsize=6.9, color=C_MUTED)
    ax3b.text(0.25, 1, "−0.02 to +0.06", va="center", ha="left", fontsize=6.8, color=C_MUTED)
    ax3b.text(6.02, 0, "+5.37–6.26 y", va="center", ha="left", fontsize=7.3, weight="bold", color=C_ORANGE)
    ax3b.set_yticks([2, 1, 0])
    ax3b.set_yticklabels(["Pure amp", "Pure shift", "Amp-matched\nswap"], fontsize=7.3, color=C_TEXT)
    ax3b.set_xlim(-0.5, 10.7)
    ax3b.set_xticks([0, 3, 6])
    ax3b.tick_params(axis="x", labelsize=7.1, colors=C_MUTED)
    ax3b.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax3b.spines[sp].set_visible(False)
    ax3b.spines["bottom"].set_color(C_AXIS)
    ax3b.spines["left"].set_color(C_AXIS)
    ax.text(83.3, 16.5, "T-wave morphology drives shift; upslope bulge vs placebo", ha="center", va="center", fontsize=7.0, weight="bold", color=C_ORANGE)

    ax.plot([2.2, 97.8], [11.6, 11.6], color=C_NAVY, lw=1.1)
    ax.text(50.0, 7.6, "Retraining-free counterfactual auditing explains discordant in vivo AI-ECG age shifts.", ha="center", va="center", fontsize=8.4, weight="bold", color=C_NAVY)
    ax.text(50.0, 3.6, "Resting, time-matched acquisition is advisable for follow-up; model-specific auditing and confounder control should precede pharmacodynamic use.", ha="center", va="center", fontsize=7.6, color=C_MUTED)

    stem = args.out_dir / "Graphic_Abstract"
    fig.savefig(f"{stem}.pdf", dpi=600)
    fig.savefig(f"{stem}.png", dpi=300)
    if args.tiff:
        fig.savefig(f"{stem}.tiff", dpi=600, facecolor="white")
        with Image.open(f"{stem}.tiff") as im:
            im.convert("RGB").save(f"{stem}.tiff", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(f"Graphic Abstract saved -> {stem}.pdf / .png")


if __name__ == "__main__":
    main()
