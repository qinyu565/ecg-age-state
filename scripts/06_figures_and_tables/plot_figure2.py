#!/usr/bin/env python3
"""Reproduce Main Figure 2: Synthetic dose-response curves for T-wave upslope half-width across 24 single-lead models.

Inputs (from RESULTS_ROOT/synthetic/):
  - ptbxl_fold10_dose_grid.json
  - chapman_dose_grid.json
  - healthy_reference_percentiles.json

Outputs (under OUTPUTS_ROOT/figures/Figure_2/):
  - Figure_2.pdf, Figure_2.png (plus Figure_2.tiff with --tiff), Figure_2_source_data.csv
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
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT

LEADS = ("II", "V5")
COHORTS = ("PTB-XL", "Chapman")
ARCHS = ("CNN", "ResNet")
METHODS = ("O", "B")
TRAINS = ("all", "healthy")
COLORS = {
    ("CNN", "all"): "#1B4F72",
    ("CNN", "healthy"): "#5DADE2",
    ("ResNet", "all"): "#A04000",
    ("ResNet", "healthy"): "#F0A35E",
}


def load_data(results_root: Path):
    syn = results_root / "synthetic"
    files = {"PTB-XL": syn / "ptbxl_fold10_dose_grid.json", "Chapman": syn / "chapman_dose_grid.json"}
    pcts = json.loads((syn / "healthy_reference_percentiles.json").read_text(encoding="utf-8"))
    data = {}
    for cohort in COHORTS:
        r = json.loads(files[cohort].read_text(encoding="utf-8"))
        grid = list(r["grid_w"])
        for lead in LEADS:
            c = r["leads"][lead]["common"]
            ref_d = pcts[cohort][lead]
            d = {
                "grid": grid,
                "x": {m: np.asarray(c["x_ms_mean_by_level"][m], float) for m in METHODS},
                "curves": {},
                "slope": {},
                "ref": (ref_d["offset_lo_ms"], ref_d["offset_hi_ms"], (ref_d["p2_5_ms"], ref_d["median_ms"], ref_d["p97_5_ms"], ref_d["n"])),
            }
            ns = set()
            for arch in ARCHS:
                for meth in METHODS:
                    for trn in TRAINS:
                        k = f"{arch}_{meth}_{trn}"
                        lv = c["levels"][k]
                        mean = np.array([v["mean"] for v in lv], float)
                        lo = np.array([v["ci95"][0] for v in lv], float)
                        hi = np.array([v["ci95"][1] for v in lv], float)
                        ns.update(v["n"] for v in lv)
                        s = c["shape"][k]["S13_slope"]
                        ns.add(s["n"])
                        d["curves"][(arch, meth, trn)] = (mean, lo, hi, [v["n"] for v in lv])
                        d["slope"][(arch, meth, trn)] = (s["mean"], s["ci95"][0], s["ci95"][1], s["n"], s["frac_positive"])
            d["n"] = ns.pop()
            data[(cohort, lead)] = d
    return data


def export_csv(data, out_dir: Path) -> Path:
    path = out_dir / "Figure_2_source_data.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "cohort", "lead", "architecture", "training_population", "editing_method", "row_type", "w", "x_measured_halfwidth_change_ms", "n", "mean", "ci95_low", "ci95_high", "frac_positive", "note"])
        for i, key in enumerate([(c, l) for c in COHORTS for l in LEADS]):
            d = data[key]
            panel = "ABCD"[i]
            for (arch, meth, trn), (mean, lo, hi, ns) in d["curves"].items():
                for j, wv in enumerate(d["grid"]):
                    w.writerow([panel, *key, arch, trn, "whole_beat" if meth == "O" else "local", "level", wv, f"{d['x'][meth][j]:.4f}", ns[j], f"{mean[j]:.4f}", f"{lo[j]:.4f}", f"{hi[j]:.4f}", "", "predicted-age change, years"])
            for (arch, meth, trn), (m, lo, hi, n, fp) in d["slope"].items():
                w.writerow(["E", *key, arch, trn, "whole_beat" if meth == "O" else "local", "primary_slope", "0.70-1.30", "", n, f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{fp:.4f}", "years/10 ms, Student-t 95% CI"])
    return path


def render(data, out_dir: Path, save_tiff: bool = False) -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.95,
            "xtick.major.width": 0.85,
            "ytick.major.width": 0.85,
            "xtick.major.size": 3.8,
            "ytick.major.size": 3.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    C_TEXT, C_GRID, C_ZERO, C_SHADE, C_REF = "#1C2833", "#ECEFF1", "#99A3A4", "#EBF2F7", "#7F8C8D"
    panel_titles = {
        ("PTB-XL", "II"): "PTB-XL, lead II (n = {n} participants)",
        ("PTB-XL", "V5"): "PTB-XL, lead V5 (n = {n} participants)",
        ("Chapman", "II"): "Chapman, lead II (n = {n:,} records)",
        ("Chapman", "V5"): "Chapman, lead V5 (n = {n:,} records)",
    }
    arch_train_lbl = {
        ("CNN", "all"): "CNN, all-ECG training",
        ("CNN", "healthy"): "CNN, healthy-only training",
        ("ResNet", "all"): "ResNet, all-ECG training",
        ("ResNet", "healthy"): "ResNet, healthy-only training",
    }

    fig = plt.figure(figsize=(8.3, 10.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22, left=0.085, right=0.985, top=0.965, bottom=0.475)
    keys = [(c, l) for c in COHORTS for l in LEADS]
    axes = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]

    allv = np.concatenate([np.r_[lo, hi] for d in data.values() for (_, lo, hi, _) in d["curves"].values()])
    ylim = (np.floor(allv.min()) - 0.5, np.ceil(allv.max()) + 0.5)

    for i, (ax, key) in enumerate(zip(axes, keys)):
        d = data[key]
        xo = d["x"]["O"]
        ax.axvspan(xo[2], xo[9], color=C_SHADE, zorder=0, lw=0)
        off_lo, off_hi, _ = d["ref"]
        for xv in (off_lo, off_hi):
            ax.axvline(xv, color=C_REF, lw=0.9, ls=(0, (5, 2, 1, 2)), zorder=1)
        ax.axhline(0, color=C_ZERO, lw=0.8, ls=":", zorder=1)
        ax.axvline(0, color=C_ZERO, lw=0.8, ls=":", zorder=1)
        ax.grid(True, axis="y", color=C_GRID, lw=0.7, zorder=0)
        for arch in ARCHS:
            for trn in TRAINS:
                col = COLORS[(arch, trn)]
                for meth in METHODS:
                    mean, lo, hi, _ = d["curves"][(arch, meth, trn)]
                    x = d["x"][meth]
                    xx, yy = np.insert(x, 6, 0.0), np.insert(mean, 6, 0.0)
                    ax.plot(xx, yy, color=col, lw=1.35, ls="-" if meth == "O" else (0, (4, 2)), zorder=3)
                    ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="o", ms=3.3, color=col, mfc=col if meth == "O" else "white", mec=col, mew=0.9, elinewidth=0.8, capsize=1.6, capthick=0.7, zorder=4)
        ax.set_xlim(-27, 27)
        ax.set_ylim(*ylim)
        ax.set_xticks([-20, -10, 0, 10, 20])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=9, colors=C_TEXT)
        ax.set_xlabel("Measured half-width change, ms", fontsize=9.2, color=C_TEXT)
        if i % 2 == 0:
            ax.set_ylabel("Predicted-age change, years", fontsize=9.2, color=C_TEXT)
        ax.text(-0.115, 1.075, "ABCD"[i], transform=ax.transAxes, fontsize=13, weight="bold", color=C_TEXT, ha="left", va="bottom")
        ax.text(-0.04, 1.075, panel_titles[key].format(n=d["n"]), transform=ax.transAxes, fontsize=9.6, weight="bold", color=C_TEXT, ha="left", va="bottom")

    axL = fig.add_axes([0.03, 0.385, 0.94, 0.05])
    axL.axis("off")
    handles = [Patch(facecolor=COLORS[(a, t)], edgecolor="none") for a in ARCHS for t in TRAINS] + [
        Line2D([0], [0], color="#34495E", lw=1.35, marker="o", ms=4, mfc="#34495E"),
        Line2D([0], [0], color="#34495E", lw=1.35, ls=(0, (4, 2)), marker="o", ms=4, mfc="white"),
        Patch(facecolor=C_SHADE, edgecolor="#C9D6E2", lw=0.5),
        Line2D([0], [0], color=C_REF, lw=0.9, ls=(0, (5, 2, 1, 2))),
    ]
    labels = [arch_train_lbl[(a, t)] for a in ARCHS for t in TRAINS] + [
        "Whole-beat editing",
        "Local editing",
        "Primary range (0.70–1.30×)",
        "Healthy 2.5th–97.5th percentiles",
    ]
    axL.legend(handles, labels, loc="center", ncol=4, frameon=True, facecolor="#F8F9FA", edgecolor="#E5E8EB", fontsize=8.0, columnspacing=1.1, handlelength=2.4, labelspacing=0.45, borderpad=0.5)

    gsE = fig.add_gridspec(1, 2, wspace=0.06, left=0.30, right=0.985, top=0.325, bottom=0.05)
    axE = [fig.add_subplot(gsE[0, j]) for j in range(2)]
    rows, ypos, y = [], [], 0.0
    for lead in LEADS:
        for arch in ARCHS:
            for meth in METHODS:
                for trn in TRAINS:
                    rows.append((lead, arch, meth, trn))
                    ypos.append(y)
                    y += 1.0
        y += 0.7
    ypos = np.array(ypos)
    m_short = {"O": "Whole-beat", "B": "Local"}
    t_short = {"all": "All", "healthy": "Healthy"}
    row_labels = [f"{a} · {m_short[m]} · {t_short[t]}" for _, a, m, t in rows]
    allE = [v for d in data.values() for (m, lo, hi, _, _) in d["slope"].values() for v in (lo, hi)]
    xE = (np.floor(min(allE) * 2) / 2 - 0.25, np.ceil(max(allE) * 2) / 2 + 0.25)

    for j, (ax, cohort) in enumerate(zip(axE, COHORTS)):
        ax.grid(True, axis="x", color=C_GRID, lw=0.7, zorder=0)
        for yv, (lead, arch, meth, trn) in zip(ypos, rows):
            m, lo, hi, _, _ = data[(cohort, lead)]["slope"][(arch, meth, trn)]
            col = COLORS[(arch, trn)]
            ax.errorbar(m, yv, xerr=[[m - lo], [hi - m]], fmt="s" if meth == "O" else "D", ms=4.6, color=col, mfc=col if meth == "O" else "white", mec=col, mew=1.0, elinewidth=1.1, capsize=2.2, capthick=0.9, zorder=3)
        ax.set_ylim(ypos.max() + 0.8, -0.8)
        ax.set_xlim(*xE)
        ax.set_yticks(ypos)
        ax.set_yticklabels(row_labels if j == 0 else [], fontsize=8.2, color=C_TEXT)
        ax.tick_params(axis="x", labelsize=9, colors=C_TEXT)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("Primary slope, years/10 ms (95% CI)", fontsize=9.2, color=C_TEXT)
        ax.set_title(cohort, fontsize=9.6, weight="bold", color=C_TEXT, pad=4)

    for k, lead in enumerate(LEADS):
        yc = ypos[k * 8 : (k + 1) * 8]
        axE[0].annotate(f"Lead {lead}", xy=(-0.62, (yc[0] + yc[-1]) / 2), xycoords=("axes fraction", "data"), rotation=90, ha="center", va="center", fontsize=9.2, weight="bold", color=C_TEXT)
        axE[0].plot([-0.585, -0.585], [yc[0] - 0.3, yc[-1] + 0.3], transform=axE[0].get_yaxis_transform(), color=C_TEXT, lw=0.8, clip_on=False)
    axE[0].text(-0.72, 1.075, "E", transform=axE[0].transAxes, fontsize=13, weight="bold", color=C_TEXT, ha="left", va="bottom")

    stem = out_dir / "Figure_2"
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
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Figure_2")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(args.results_root)
    csv_p = export_csv(data, args.out_dir)
    stem = render(data, args.out_dir, save_tiff=args.tiff)
    print(f"Figure 2 saved -> {stem}.pdf / .png (+ {csv_p.name})")


if __name__ == "__main__":
    main()
