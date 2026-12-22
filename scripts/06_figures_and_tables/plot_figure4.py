#!/usr/bin/env python3
"""Reproduce Main Figure 4: Synthetic dose-response of the public 12-lead clinical model (Lima et al., official x2 scale).

Inputs (from RESULTS_ROOT/):
  - figure_inputs/Figure_4_source_data.csv
  - synthetic/lima_halfwidth_x2_combined.json
  - synthetic/lima_jt_x2_combined.json
  - synthetic/lima_jt_own_fold10.json
  - synthetic/lima_jt_own_chapman.json

Outputs (under OUTPUTS_ROOT/figures/Figure_4/):
  - Figure_4.pdf, Figure_4.png (plus Figure_4.tiff with --tiff), Figure_4_source_data.csv
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT


def load_data(results_root: Path):
    syn = results_root / "synthetic"
    dose = json.loads((syn / "lima_halfwidth_x2_combined.json").read_text(encoding="utf-8"))
    jt = json.loads((syn / "lima_jt_x2_combined.json").read_text(encoding="utf-8"))
    src = pd.read_csv(results_root / "figure_inputs/Figure_4_source_data.csv")
    data = {}
    for cohort, own_file in (("fold10", "lima_jt_own_fold10.json"), ("chapman", "lima_jt_own_chapman.json")):
        da = dose["cohorts"][cohort]["anchors"]["II"]
        ja = jt["cohorts"][cohort]["anchors"]["II"]
        own = json.loads((syn / own_file).read_text(encoding="utf-8"))
        slopes = [g["curve"]["M4"]["mean"] for lead in ("II", "V5") for g in own["anchors"][lead]["own_models"].values()]

        sub_u = src[(src["cohort"] == cohort) & (src["experiment"] == "upslope_halfwidth")].sort_values("x_ms")
        sub_j = src[(src["cohort"] == cohort) & (src["experiment"] == "jt_uniform_stretch")].sort_values("x_ms")

        xu = sub_u["x_ms"].to_numpy(float)
        yu = sub_u["y_mean_years"].to_numpy(float)
        hu = 0.5 * (sub_u["ci95_high_years"].to_numpy(float) - sub_u["ci95_low_years"].to_numpy(float))
        w_vals = sub_u["level_label"].str.replace("w=", "", regex=False).astype(float).to_numpy()
        c_mask = (w_vals >= 0.70) & (w_vals <= 1.30) & (w_vals != 1.0)

        xj = sub_j["x_ms"].to_numpy(float)
        yj = sub_j["y_mean_years"].to_numpy(float)
        hj = 0.5 * (sub_j["ci95_high_years"].to_numpy(float) - sub_j["ci95_low_years"].to_numpy(float))

        data[cohort] = {
            "upslope": {
                "x": xu,
                "win": (float(xu[c_mask].min()), float(xu[c_mask].max())),
                "raw_all12": (yu, hu),
                "slopes": {"raw_all12": da["curve"]["S13"], "in_dist": da["in_distribution"]},
            },
            "jt": {
                "x": xj,
                "win": (-22.5, 22.5),
                "raw_all12": (yj, hj),
                "n_main_M4": int(ja["curve"]["M4"]["n"]),
                "own_range": (min(slopes), max(slopes)),
                "slopes": {"raw_all12": ja["curve"]["M4"], "in_dist": ja["in_distribution"]},
            },
        }
    return data


def render(data, out_dir: Path, save_tiff: bool = False) -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.9,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    C_PTB, C_CHAP = "#1B4F72", "#D35400"
    C_OWN_FILL, C_OWN_EDGE = "#247A6B", "#1B6356"
    C_SHADE, C_SHADE_EDGE = "#EDF4FA", "#9FBAD2"
    C_ZERO, C_GRID, C_TEXT = "#95A5A6", "#F1F3F5", "#1C2833"

    fig = plt.figure(figsize=(8.6, 7.05), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.088, right=0.978, top=0.845, bottom=0.078, hspace=0.35, wspace=0.14)
    axA, axB, axC, axD = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    intervals = [panel[edit]["raw_all12"] for panel in data.values() for edit in ("upslope", "jt")]
    ymin = min(float(np.min(m - h)) for m, h in intervals)
    ymax = max(float(np.max(m + h)) for m, h in intervals)
    ylim = (min(-6.6, np.floor(ymin) - 0.5), max(5.2, np.ceil(ymax) + 0.5))

    def style_ax(ax, xlim, xticks, show_y, xlabel):
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks(xticks)
        ax.set_yticks([-6, -4, -2, 0, 2, 4])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=9.0, colors=C_TEXT, pad=3)
        ax.grid(True, axis="y", color=C_GRID, lw=0.65, zorder=0)
        ax.axhline(0, color=C_ZERO, lw=0.8, ls=":", zorder=1)
        ax.axvline(0, color=C_ZERO, lw=0.8, ls=":", zorder=1)
        ax.set_xlabel(xlabel, fontsize=9.0, color=C_TEXT, labelpad=4)
        if show_y:
            ax.set_ylabel("Δ Predicted 12-lead ECG age, years", fontsize=9.0, color=C_TEXT, labelpad=4)
        else:
            ax.set_yticklabels([])

    def fmt_ci(s, ci_key="ci"):
        ci = s[ci_key]
        return f"{s['mean']:.2f} ({ci[0]:.2f}–{ci[1]:.2f})"

    def add_stat_box(ax, slopes, accent, own=None):
        main_s, sub_s = slopes["raw_all12"], slopes["in_dist"]
        lines = [
            f"Primary: {fmt_ci(main_s)} y/10 ms",
            f"In-range: {fmt_ci(sub_s, 'ci95_norm')} · Pos: {main_s['prop_pos']:.1%}",
        ]
        if own is not None:
            lines.append(f"Single-lead range: {own[0]:.2f}–{own[1]:.2f} y/10 ms")
        ax.text(0.97, 0.045, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom", fontsize=7.35, color=C_TEXT, linespacing=1.35, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", lw=0.75, alpha=0.96), zorder=7)
        ax.text(0.020, 0.945, "Holm $P$ < 0.001", transform=ax.transAxes, ha="left", va="top", fontsize=6.9, color=accent, weight="bold", zorder=7)

    for ax, cohort, tag, color, title in [
        (axA, "fold10", "A", C_PTB, "PTB-XL: upslope half-width ($n$ = 465)"),
        (axB, "chapman", "B", C_CHAP, "Chapman: upslope half-width ($n$ = 3,513)"),
    ]:
        up = data[cohort]["upslope"]
        x, (lo_w, hi_w), (m_rw, h_rw) = up["x"], up["win"], up["raw_all12"]
        ax.axvspan(lo_w, hi_w, color=C_SHADE, alpha=0.95, zorder=0)
        ax.axvline(lo_w, color=C_SHADE_EDGE, lw=0.75, ls="--", zorder=1)
        ax.axvline(hi_w, color=C_SHADE_EDGE, lw=0.75, ls="--", zorder=1)
        ax.text(0.0, ylim[1] - 0.35, "Primary 0.70–1.30×", ha="center", va="top", fontsize=7.2, color="#4A6B8A", weight="bold", bbox=dict(facecolor=C_SHADE, edgecolor="none", pad=1.2), zorder=6)
        ax.fill_between(x, m_rw - h_rw, m_rw + h_rw, color=color, alpha=0.14, lw=0, zorder=3)
        ax.errorbar(x, m_rw, yerr=h_rw, color=color, lw=2.05, marker="o", ms=4.8, mfc=color, mec="white", mew=0.65, ecolor=color, elinewidth=1.0, capsize=2.1, capthick=0.85, zorder=5)
        style_ax(ax, (-26.0, 26.0), [-20, -10, 0, 10, 20], ax is axA, "Measured Δ half-width (lead II median beat), ms")
        ax.text(-0.08 if ax is axA else -0.04, 1.055, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, weight="bold", color=C_TEXT)
        ax.text(0.01 if ax is axA else 0.04, 1.055, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=9.3, weight="bold", color=C_TEXT)
        add_stat_box(ax, up["slopes"], color)

    for ax, cohort, tag, color, label in [(axC, "fold10", "C", C_PTB, "PTB-XL"), (axD, "chapman", "D", C_CHAP, "Chapman")]:
        jt = data[cohort]["jt"]
        x, (lo_w, hi_w), (m_all, h_all) = jt["x"], jt["win"], jt["raw_all12"]
        n_m4 = jt["n_main_M4"]
        title = f"{label}: uniform JT stretch ($n$ = {n_m4:,} main)"
        ax.axvspan(lo_w, hi_w, color=C_SHADE, alpha=0.95, zorder=0)
        ax.axvline(lo_w, color=C_SHADE_EDGE, lw=0.75, ls="--", zorder=1)
        ax.axvline(hi_w, color=C_SHADE_EDGE, lw=0.75, ls="--", zorder=1)
        ax.text(0.0, ylim[1] - 0.35, "Primary ±11.25, ±22.5 ms", ha="center", va="top", fontsize=7.2, color="#4A6B8A", weight="bold", bbox=dict(facecolor=C_SHADE, edgecolor="none", pad=1.2), zorder=6)
        own_lo, own_hi = jt["own_range"]
        xb = np.linspace(-45.0, 45.0, 100)
        ax.fill_between(xb, own_lo * xb / 10.0, own_hi * xb / 10.0, color=C_OWN_FILL, alpha=0.18, lw=0, zorder=2)
        ax.plot(xb, own_lo * xb / 10.0, color=C_OWN_EDGE, lw=0.95, ls=":", alpha=0.85, zorder=2)
        ax.plot(xb, own_hi * xb / 10.0, color=C_OWN_EDGE, lw=0.95, ls=":", alpha=0.85, zorder=2)
        ax.fill_between(x, m_all - h_all, m_all + h_all, color=color, alpha=0.14, lw=0, zorder=3)
        ax.errorbar(x, m_all, yerr=h_all, color=color, lw=2.05, marker="o", ms=4.8, mfc=color, mec="white", mew=0.65, ecolor=color, elinewidth=1.0, capsize=2.1, capthick=0.85, zorder=5)
        style_ax(ax, (-49.0, 49.0), [-45, -30, -15, 0, 15, 30, 45], ax is axC, "Nominal uniform Δ JT stretching, ms")
        ax.text(-0.08 if ax is axC else -0.04, 1.055, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, weight="bold", color=C_TEXT)
        ax.text(0.01 if ax is axC else 0.04, 1.055, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=9.3, weight="bold", color=C_TEXT)
        add_stat_box(ax, jt["slopes"], color, (own_lo, own_hi))

    leg_handles = [
        Line2D([0], [0], color=C_PTB, lw=2.05, marker="o", ms=4.8, mfc=C_PTB, mec="white", mew=0.65),
        Line2D([0], [0], color=C_CHAP, lw=2.05, marker="o", ms=4.8, mfc=C_CHAP, mec="white", mew=0.65),
        Patch(facecolor=C_OWN_FILL, alpha=0.22, edgecolor=C_OWN_EDGE, lw=0.95, ls=":"),
        Patch(facecolor=C_SHADE, edgecolor=C_SHADE_EDGE, lw=0.75, ls="--"),
    ]
    fig.legend(leg_handles, ["PTB-XL 12-lead (mean ± 95% CI)", "Chapman 12-lead (mean ± 95% CI)", "24 single-lead models JT range", "Primary fitting window"], loc="upper center", bbox_to_anchor=(0.53, 0.992), ncol=2, frameon=False, fontsize=8.6, columnspacing=2.2, handlelength=2.1, labelspacing=0.40)

    stem = out_dir / "Figure_4"
    fig.savefig(f"{stem}.pdf", dpi=600)
    fig.savefig(f"{stem}.png", dpi=300)
    if save_tiff:
        fig.savefig(f"{stem}.tiff", dpi=600, facecolor="white")
        with Image.open(f"{stem}.tiff") as im:
            im.convert("RGB").save(f"{stem}.tiff", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    return stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Figure_4")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(args.results_root)
    shutil.copy2(args.results_root / "figure_inputs/Figure_4_source_data.csv", args.out_dir / "Figure_4_source_data.csv")
    stem = render(data, args.out_dir, save_tiff=args.tiff)
    print(f"Figure 4 saved -> {stem}.pdf / .png")


if __name__ == "__main__":
    main()
