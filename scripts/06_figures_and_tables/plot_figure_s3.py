#!/usr/bin/env python3
"""Reproduce Supplemental Figure S3: Three-segment duration editing and additive prediction (fold 9).

Inputs (from RESULTS_ROOT/synthetic/):
  - three_segment_additive_check.json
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
from PIL import Image

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Figure_S3")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    d = json.loads((args.results_root / "synthetic/three_segment_additive_check.json").read_text(encoding="utf-8"))

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "axes.unicode_minus": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(7.2, 4.85), layout="constrained", facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 3])
    a0 = fig.add_subplot(gs[0, :])
    a0.set_axis_off()
    a0.set(xlim=(0, 1), ylim=(0, 1))
    a0.text(0, 0.94, "A   Repolarization segments", weight="bold", fontsize=10)
    knots = [0.07, 0.44, 0.60, 0.92]
    for x, name in zip(knots, ["J point", "Half-maximum", "T peak", "T offset"]):
        a0.plot([x, x], [0.26, 0.54], lw=1, color="#40525d")
        a0.text(x, 0.61, name, ha="center", fontsize=9)
    for x, y, name, color in zip(knots, knots[1:], ["J to half-maximum", "Upslope half-width", "Peak to offset"], ["#637c91", "#af5536", "#328267"]):
        a0.plot([x, y], [0.40, 0.40], color=color, lw=4, solid_capstyle="butt")
        a0.text((x + y) / 2, 0.12, name, ha="center", fontsize=8, color=color)

    for i, (tail, title) in enumerate([("compress", "Tail compression"), ("shift", "Tail translation")]):
        ax = fig.add_subplot(gs[1, i])
        ax.set_title("BC"[i] + "   " + title, loc="left", fontsize=10, weight="bold")
        combos = d["tails"][tail]["combos"]
        keys = list(combos.keys())
        for j, key in enumerate(keys):
            entry = combos[key]
            for v, ofs, c, marker, lbl in [("M_O", -0.18, "#215976", "o", "Whole-beat"), ("M_B", 0.0, "#328267", "s", "Local"), ("P", 0.18, "#af5536", "D", "Additive")]:
                mean, lo, hi = entry[v]
                ax.plot([lo, hi], [j + ofs, j + ofs], color=c, lw=1.1)
                ax.plot(mean, j + ofs, marker, color=c, ms=3.8, label=lbl if j == 0 else None)
        ax.set_yticks(range(len(keys)), [k.replace("_", " · ") for k in keys] if i == 0 else [""] * len(keys), fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 4.5)
        ax.set_xlabel("Slope (years/10 ms)", fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 1:
            ax.legend(loc="lower right", frameon=False, fontsize=7.5)

    stem = args.out_dir / "Figure_S3"
    fig.savefig(f"{stem}.pdf", dpi=400)
    fig.savefig(f"{stem}.png", dpi=400)
    if args.tiff:
        fig.savefig(f"{stem}.tiff", dpi=400, facecolor="white")
        with Image.open(f"{stem}.tiff") as im:
            im.convert("RGB").save(f"{stem}.tiff", compression="tiff_lzw", dpi=(400, 400))
    plt.close(fig)
    print(f"Figure S3 saved -> {stem}.pdf / .png")


if __name__ == "__main__":
    main()
