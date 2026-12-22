#!/usr/bin/env python3
"""Reproduce Main Figure 3: Proportion of synthetic edits outside healthy 95% reference ranges across editing levels.

Inputs (from RESULTS_ROOT/synthetic/):
  - in_distribution_audit.json
  - ptbxl_fold10_dose_grid.json
  - chapman_dose_grid.json

Outputs (under OUTPUTS_ROOT/figures/Figure_3/):
  - Figure_3.pdf, Figure_3.png (plus Figure_3.tiff with --tiff), Figure_3_source_data.csv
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
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT

LEAD = "II"
COHORTS = ("ptbxl_fold10", "chapman")
GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5]
CENTRAL = [0.9, 0.95, 1.05, 1.1]
PRIMARY_JT = [-22.5, -11.25, 11.25, 22.5]
COL = {"ptbxl_fold10": "#1B4F72", "chapman": "#B9770E"}
C_TEXT, C_MUTED, C_GRID = "#1C2833", "#566573", "#ECEFF1"
G_DARK, G_PALE, G_EDGE, R_FILL = "#CDEBD8", "#EAF6EE", "#3C8D5A", "#FBE9E7"


def load_data(results_root: Path):
    syn = results_root / "synthetic"
    r = json.loads((syn / "in_distribution_audit.json").read_text(encoding="utf-8"))["cohorts"]
    dose_files = {"ptbxl_fold10": syn / "ptbxl_fold10_dose_grid.json", "chapman": syn / "chapman_dose_grid.json"}
    data = {}
    for c in COHORTS:
        d = r[c][LEAD]
        a = d["a_dose_out_of_bounds"]
        jt = d["jt_dose_out_of_bounds"]
        x_ms = json.loads(dose_files[c].read_text(encoding="utf-8"))["leads"][LEAD]["common"]["x_ms_mean_by_level"]["O"]
        data[c] = {
            "a_abs": np.array([100 * x["out_self95"] for x in a]),
            "a_adj": np.array([100 * x["cond_out95"] for x in a]),
            "jt_d": np.array([x["d_ms"] for x in jt]),
            "jt_abs": np.array([100 * x["out_self95"] for x in jt]),
            "jt_adj": np.array([100 * x["cond_rr_out95"] for x in jt]),
            "x_ms": np.array(x_ms),
        }
    return data


def export_csv(data, out_dir: Path) -> Path:
    path = out_dir / "Figure_3_source_data.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["edit", "cohort", "lead", "level", "measured_change_ms", "pct_outside_absolute95", "pct_outside_adjusted95"])
        for c in COHORTS:
            d = data[c]
            for i, g in enumerate(GRID):
                w.writerow(["upslope_half_width", c, LEAD, g, f"{d['x_ms'][i]:.2f}", f"{d['a_abs'][i]:.2f}", f"{d['a_adj'][i]:.2f}"])
            for i, dm in enumerate(d["jt_d"]):
                w.writerow(["uniform_JT", c, LEAD, dm, dm, f"{d['jt_abs'][i]:.2f}", f"{d['jt_adj'][i]:.2f}"])
    return path


def _within_range(data, key: str, idx: list[int]) -> tuple[str, str]:
    vals = [100.0 - data[c][key][i] for c in COHORTS for i in idx]
    return f"{min(vals):.0f}", f"{max(vals):.0f}"


def render(data, out_dir: Path, save_tiff: bool = False) -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.95,
        }
    )
    fig = plt.figure(figsize=(8.3, 4.15), facecolor="white")
    axA = fig.add_axes([0.105, 0.29, 0.49, 0.61])
    axB = fig.add_axes([0.665, 0.29, 0.325, 0.61])
    cidx = [GRID.index(w) for w in CENTRAL]
    lo, hi = _within_range(data, "a_abs", cidx)

    def _style(ax):
        ax.set_ylim(-3, 108)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(True, axis="y", color=C_GRID, lw=0.7, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8.5, colors=C_TEXT)

    x = np.array([i if i < 6 else i + 1 for i in range(12)], float)
    axA.axvspan(1.5, 10.5, color=G_PALE, lw=0, zorder=0)
    axA.axvspan(3.5, 8.5, color=G_DARK, lw=0, zorder=0)
    for a0, a1 in ((-0.6, 1.5), (10.5, 12.6)):
        axA.axvspan(a0, a1, color=R_FILL, lw=0, zorder=0)
    axA.axvline(6, color="#99A3A4", lw=0.8, ls=":", zorder=1)
    p, ch = data["ptbxl_fold10"]["x_ms"], data["chapman"]["x_ms"]
    fmt = lambda v: f"{v:+.0f}".replace("-", "−")
    labels = [f"{g:.2f}\n{fmt(p[i])}\n{fmt(ch[i])}" for i, g in enumerate(GRID)]
    axA.set_xticks(list(x) + [6])
    axA.set_xticklabels(labels + ["1.00\n0\n0"], fontsize=7.2, linespacing=1.25)
    for k, name in enumerate(("Level (×)", "PTB-XL (ms)", "Chapman (ms)")):
        axA.text(-0.012, -0.045 - k * 0.062, name, transform=axA.transAxes, ha="right", va="top", fontsize=6.8, color=C_MUTED)
    axA.set_xlim(-0.6, 12.6)
    axA.set_xlabel("Editing level and measured half-width change, ms", fontsize=8.8, color=C_TEXT)
    for xv in (2.5, 9.5):
        axA.text(xv, 101, "Primary range\n0.70–1.30×", ha="center", va="top", fontsize=7.2, color=G_EDGE)
    for c in COHORTS:
        axA.plot(x, data[c]["a_abs"], color=COL[c], lw=1.8, marker="o", ms=4, mec="white", mew=0.6, zorder=4)
    axA.text(6, 62, f"Central 4 levels (±2–5 ms)\n{lo}%–{hi}% within\nabsolute range", ha="center", va="center", fontsize=7.8, color=G_EDGE, weight="bold", linespacing=1.3, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=G_EDGE, lw=0.7, alpha=0.92), zorder=6)
    for xv in (0.45, 11.55):
        axA.text(xv, 40, "Extreme\nlevels", ha="center", va="center", fontsize=7.4, color="#A93226", linespacing=1.2, zorder=6)
    axA.set_ylabel("Edits outside healthy 95% range, %", fontsize=8.8, color=C_TEXT)
    _style(axA)
    axA.text(-0.1, 1.04, "A", transform=axA.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
    axA.text(-0.02, 1.04, "Upslope half-width editing", transform=axA.transAxes, fontsize=9.4, weight="bold", color=C_TEXT, va="bottom")

    d0 = data["ptbxl_fold10"]["jt_d"]
    axB.axvspan(-28.125, 28.125, color=G_PALE, lw=0, zorder=0)
    for a0, a1 in ((-50, -28.125), (28.125, 50)):
        axB.axvspan(a0, a1, color=R_FILL, lw=0, zorder=0)
    for xv in (-39, 39):
        axB.text(xv, 100, "Extreme\nlevels", ha="center", va="center", fontsize=7.4, color="#A93226", linespacing=1.2, zorder=6)
    axB.axvline(0, color="#99A3A4", lw=0.8, ls=":", zorder=1)
    for c in COHORTS:
        axB.plot(d0, data[c]["jt_abs"], color=COL[c], lw=1.8, marker="o", ms=4, mec="white", mew=0.6, zorder=4)
    pidx = [list(d0).index(v) for v in PRIMARY_JT]
    jlo, jhi = _within_range(data, "jt_abs", pidx)
    axB.text(0, 84, f"Primary range (±11.25, ±22.5 ms)\n{jlo}%–{jhi}% within absolute range", ha="center", va="center", fontsize=7.6, color=G_EDGE, weight="bold", linespacing=1.3, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=G_EDGE, lw=0.7, alpha=0.92), zorder=6)
    axB.set_xticks([-45, -22.5, 0, 22.5, 45])
    axB.set_xticklabels(["−45", "−22.5", "0", "22.5", "45"], fontsize=8.3)
    axB.set_xlim(-50, 50)
    axB.set_xlabel("JT change, ms", fontsize=8.8, color=C_TEXT)
    _style(axB)
    axB.text(-0.17, 1.04, "B", transform=axB.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
    axB.text(-0.03, 1.04, "Uniform full-JT stretching", transform=axB.transAxes, fontsize=9.4, weight="bold", color=C_TEXT, va="bottom")

    h = [Line2D([0], [0], color=COL[c], lw=1.8) for c in COHORTS]
    fig.legend(h, ["PTB-XL", "Chapman"], loc="lower center", ncol=2, frameon=False, fontsize=8.3, handlelength=2.6, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.99, 0.015, "Lead II analytic samples", ha="right", va="bottom", fontsize=7.4, color=C_MUTED)

    stem = out_dir / "Figure_3"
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
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Figure_3")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(args.results_root)
    csv_p = export_csv(data, args.out_dir)
    stem = render(data, args.out_dir, save_tiff=args.tiff)
    print(f"Figure 3 saved -> {stem}.pdf / .png (+ {csv_p.name})")


if __name__ == "__main__":
    main()
