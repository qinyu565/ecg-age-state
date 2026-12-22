#!/usr/bin/env python3
"""Reproduce Supplemental Figure S2: Exploratory dose response, paired delineation bridge, and outside-T restriction.

Inputs (from RESULTS_ROOT/synthetic/):
  - ptbxl_fold9_platform.json
  - ptbxl_fold9_delineation_bridge.json
  - ptbxl_fold10_dose_grid.json
  - chapman_dose_grid.json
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
from matplotlib.lines import Line2D
from PIL import Image

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Figure_S2")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    syn = args.results_root / "synthetic"
    base = json.loads((syn / "ptbxl_fold9_platform.json").read_text(encoding="utf-8"))
    bridge = json.loads((syn / "ptbxl_fold9_delineation_bridge.json").read_text(encoding="utf-8"))
    grids = {
        "fold10": json.loads((syn / "ptbxl_fold10_dose_grid.json").read_text(encoding="utf-8")),
        "chapman": json.loads((syn / "chapman_dose_grid.json").read_text(encoding="utf-8")),
    }

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "axes.unicode_minus": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.15), facecolor="white")
    fig.subplots_adjust(left=0.155, right=0.97, top=0.94, bottom=0.12, hspace=0.60, wspace=0.42)
    colors = ["#215976", "#a54832", "#6b5990", "#287a65"]

    for j, lead in enumerate(("II", "V5")):
        a = ax[0, j]
        cm = base["leads"][lead]["common"]
        for i, (arch, pop) in enumerate((("CNN", "all"), ("CNN", "healthy"), ("ResNet", "all"), ("ResNet", "healthy"))):
            for m, style in [("O", "-"), ("B", "--")]:
                x = cm["x_ms_mean_by_level"][m]
                y = [cm["levels"][f"{arch}_{m}_{pop}"][k]["mean"] for k in range(12)]
                a.plot(x, y, style, color=colors[i], lw=1.3)
        a.axhline(0, color=".8", lw=0.65)
        a.set_title("AB"[j] + "   Lead " + lead, loc="left", weight="bold", fontsize=10)
        a.set_xlabel("Measured half-width change (ms)", fontsize=9)
        a.set_ylabel("Predicted-age change (years)", fontsize=9)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    handles = [Line2D([], [], color=c, label=l) for c, l in zip(colors, ["CNN, all", "CNN, healthy", "ResNet, all", "ResNet, healthy"])]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)

    for a, letter, title in [(ax[1, 0], "C", "Custom minus 12SL"), (ax[1, 1], "D", "Outside-T restriction")]:
        a.set_title(letter + "   " + title, loc="left", weight="bold", fontsize=10)
        a.set_xlabel("Years/10 ms", fontsize=9)
        a.set_yticks([1, 3, 5, 7], ["II, whole-beat", "II, local", "V5, whole-beat", "V5, local"], fontsize=8.5)
        a.set_ylim(8, 0)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[1, 0].axvline(0, color=".65", lw=0.8)

    for l_idx, lead in enumerate(("II", "V5")):
        for m_idx, method in enumerate(("O", "B")):
            for i, (arch, pop) in enumerate((("CNN", "all"), ("CNN", "healthy"), ("ResNet", "all"), ("ResNet", "healthy"))):
                y = 1 + 4 * l_idx + 2 * m_idx + (i - 1.5) * 0.35
                key = f"{arch}_{method}_{pop}"
                pd_d = bridge["paired_vs_platform"][lead]["shape"][key]["S13_slope"]["paired_diff"]
                ax[1, 0].plot(pd_d["ci95"], [y, y], lw=0.9, color=colors[i])
                ax[1, 0].plot(pd_d["mean"], y, "o", ms=3.3, color=colors[i])
                for n_idx, cohort in enumerate(("fold10", "chapman")):
                    og = grids[cohort]["leads"][lead]["sensitivity_O_outside_gated"]["shape"][key]["S13_slope"]
                    yv = y + (n_idx - 0.5) * 0.13
                    ax[1, 1].plot(og["ci95"], [yv, yv], lw=0.9, color=colors[i])
                    ax[1, 1].plot(og["mean"], yv, "os"[n_idx], ms=3.3, color=colors[i])

    stem = args.out_dir / "Figure_S2"
    fig.savefig(f"{stem}.pdf", dpi=400)
    fig.savefig(f"{stem}.png", dpi=400)
    if args.tiff:
        fig.savefig(f"{stem}.tiff", dpi=400, facecolor="white")
        with Image.open(f"{stem}.tiff") as im:
            im.convert("RGB").save(f"{stem}.tiff", compression="tiff_lzw", dpi=(400, 400))
    plt.close(fig)
    print(f"Figure S2 saved -> {stem}.pdf / .png")


if __name__ == "__main__":
    main()
