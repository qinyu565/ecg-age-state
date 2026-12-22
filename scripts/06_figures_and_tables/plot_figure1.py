#!/usr/bin/env python3
"""Reproduce Main Figure 1: Study workflow, millisecond local waveform editing, and whole-beat vs local audit.

Inputs (from RESULTS_ROOT/figure_inputs/):
  - fig1_beat_II.npz, fig1_beat_II.json

Outputs (under OUTPUTS_ROOT/figures/Figure_1/):
  - Figure_1.pdf, Figure_1.png (plus Figure_1.tiff with --tiff), Figure_1_source_data.csv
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT

C_LEVEL = 1.30


def load_inputs(results_root: Path):
    beat_dir = results_root / "figure_inputs"
    z = np.load(beat_dir / "fig1_beat_II.npz")
    rep = json.loads((beat_dir / "fig1_beat_II.json").read_text(encoding="utf-8"))
    t, f = z["t_ms"], rep["fiducials_ms"]
    out = (t < f["Ton"]) | (t > rep["t_line"]["tpk"])
    if np.abs(z["EB"] - z["base"])[:, out].max() > 1e-6:
        raise ValueError("Local editing altered voltages outside T onset-T peak.")
    if np.abs(z["EO"] - z["base"])[:, out].max() > 0.01:
        raise ValueError("Whole-beat drift outside upslope exceeded 0.01 mV.")
    return z, rep


def export_csv(z, rep, out_dir: Path) -> Path:
    t, b, grid = z["t_ms"], z["base"], z["grid"]
    path = out_dir / "Figure_1_source_data.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["# representative beat", rep["cohort"], "lead", rep["lead"], "fiducials_ms", json.dumps(rep["fiducials_ms"])])
        w.writerow(["# measured half-width change (ms), whole-beat"] + [f"{v:.3f}" for v in rep["dHW_O_ms"]])
        w.writerow(["# measured half-width change (ms), local"] + [f"{v:.3f}" for v in rep["dHW_B_ms"]])
        w.writerow(["t_ms", "original_mV"] + [f"wholebeat_w{g:g}_mV" for g in grid] + [f"local_w{g:g}_mV" for g in grid])
        for i in range(len(t)):
            w.writerow(
                [f"{t[i]:g}", f"{b[i]:.6f}"]
                + [f"{v:.6f}" for v in z["EO"][:, i]]
                + [f"{v:.6f}" for v in z["EB"][:, i]]
            )
    return path


def render(z, rep, out_dir: Path, save_tiff: bool = False) -> Path:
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
    C_TEXT, C_MUTED, C_AMBER = "#1C2833", "#4A5568", "#B9770E"
    cmap = LinearSegmentedColormap.from_list("dose", ["#2166AC", "#92C5DE", "#F4A582", "#B2182B"])

    t, b = z["t_ms"].astype(float), z["base"].astype(float)
    grid = z["grid"].astype(float)
    f = rep["fiducials_ms"]
    ton, toff = f["Ton"], f["Toff"]
    tl = rep["t_line"]
    tpk, h1 = tl["tpk"], tl["h1"]

    fig = plt.figure(figsize=(8.3, 12.6), facecolor="white")

    # ---- A: Closed-loop workflow ----
    axA = fig.add_axes([0.0, 0.655, 1.0, 0.340])
    axA.set_xlim(0, 100)
    axA.set_ylim(0, 62)
    axA.axis("off")
    axA.text(0.8, 61.5, "A", fontsize=13, weight="bold", color=C_TEXT, va="top")

    def box(x, y, w, h, title, body, face, edge, title_y=1.15, body_gap=3.95, title_fs=8.3, body_fs=7.1):
        axA.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.22,rounding_size=1.0", fc=face, ec=edge, lw=1.0))
        axA.text(x + w / 2, y + h - title_y, title, ha="center", va="top", fontsize=title_fs, weight="bold", color=C_TEXT)
        axA.text(x + w / 2, y + h - body_gap, body, ha="center", va="top", fontsize=body_fs, color=C_MUTED, linespacing=1.32)

    def arrow(x0, y0, x1, y1, color="#5D6D7E"):
        axA.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9.5, lw=1.1, color=color, shrinkA=0, shrinkB=0))

    F_DATA, E_DATA = "#F4F6F7", "#AAB7B8"
    F_STEP, E_STEP = "#EBF2F7", "#5D8AA8"
    F_LIMA, E_LIMA = "#FDF2E9", "#C98A4B"
    F_DISS, E_DISS = "#EAF5F2", "#3E8E7E"

    XD, WD, XS, WS, W_HALF = 6.5, 29.0, 40.5, 58.0, 28.0
    XS2 = XS + W_HALF + 2.0

    for label, y0, y1 in [("Models", 49.0, 60.0), ("Synthetic", 34.0, 46.0), ("In Vivo", 17.5, 31.0), ("Dissection", 1.5, 14.5)]:
        axA.text(3.1, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=8.4, weight="bold", color=C_MUTED)

    box(XD, 49.0, WD, 11.0, "Development & scaling", "PTB-XL folds 1–8: 16,862 ECGs\n(7,125 healthy); fold 9: 2,105\n(screening & ×2 scale check)", F_DATA, E_DATA)
    box(XS, 49.0, W_HALF, 11.0, "24 single-lead median-beat models", "Leads II, V5 × CNN, ResNet\nall-ECG vs healthy-only × 3 runs\n+ 3 PR/QRS/QT positive controls", F_STEP, E_STEP)
    box(XS2, 49.0, W_HALF, 11.0, "Public 12-lead clinical model", "Lima et al. (~1.56M cohort)\nRaw 10-s ECGs, 400 Hz\nOfficial ×2 voltage scale (frozen)", F_LIMA, E_LIMA)
    arrow(XD + WD + 0.3, 54.5, XS - 0.3, 54.5)

    box(XD, 34.0, WD, 12.0, "Healthy benchmark cohorts", "PTB-XL fold 10: 465 II / 474 V5\nChapman: 3,513 II / 3,318 V5\n(normal sinus rhythm)", F_DATA, E_DATA)
    box(XS, 34.0, WS, 12.0, "Millisecond-resolution synthetic editing & quality audits",
        "12-level T-wave upslope half-width (0.50–1.50×; whole-beat & local) · 9-level uniform JT (±45 ms)\n"
        "Fidelity bounds (non-T-wave drift ≤ 0.01 mV; healthy 95% ranges) → calibrated yr/10-ms scales",
        F_STEP, E_STEP, body_gap=4.2)
    arrow(XD + WD + 0.3, 40.0, XS - 0.3, 40.0)

    box(XD, 17.5, WD, 13.5, "In vivo perturbation cohorts", "ECGRDVQ (n = 22; 5,232 ECGs)\nECGDMMLD (n = 22; 4,211 ECGs)\nUSSTDB (98 rest–squat pairs)", F_DATA, E_DATA)
    box(XS, 17.5, W_HALF, 13.5, "Physiological perturbations", "Drug-free afternoon placebo drift\n(6–7 h & 6.5–7.0 h windows)\nAcute 20-squat exercise (lead II)", F_STEP, E_STEP)
    box(XS2, 17.5, W_HALF, 13.5, "Pharmacological challenges", "Dofetilide alone peaks\nMexiletine/lidocaine + dofetilide\nECGDMMLD locked before inference", F_LIMA, E_LIMA)
    arrow(XD + WD + 0.3, 24.25, XS - 0.3, 24.25)

    box(XD, 1.5, WD, 13.0, "Paired human median beats", "Rest vs post-squat (USSTDB)\nCombination vs dofetilide &\nplacebo (ECGDMMLD 13.0 h)", F_DATA, E_DATA)
    box(XS, 1.5, WS, 13.0, "Retraining-free, physiologically realistic counterfactual dissection",
        "Smooth raised-cosine segment swapping with exact Shapley shares (3-block exercise; 6-segment drug)\n"
        "Verified by PR/QT positive controls + T-wave counterfactuals\n"
        "separating amplitude, rigid shift, and amp-matched T-wave morphology",
        F_DISS, E_DISS, body_gap=4.1)
    arrow(XD + WD + 0.3, 8.0, XS - 0.3, 8.0)

    for y_top, y_bot in [(48.8, 46.3), (33.8, 31.3), (17.3, 14.8)]:
        arrow(69.5, y_top, 69.5, y_bot, color="#5D8AA8")

    # ---- B: 12-level overlay ----
    axB = fig.add_axes([0.085, 0.390, 0.895, 0.232])
    x0, x1 = ton - 40, toff + 40
    win = (t >= x0) & (t <= x1)
    tt = np.linspace(x0, x1, 600)
    norm = (grid - 0.5) / 1.0
    for k in range(len(grid)):
        axB.plot(tt, CubicSpline(t, z["EO"][k].astype(float))(tt), color=cmap(norm[k]), lw=1.0, alpha=0.95, zorder=2)
    cs0 = CubicSpline(t, b)
    axB.plot(tt, cs0(tt), color="black", lw=1.8, zorder=3)
    va, ve = float(cs0(ton)), float(cs0(toff))
    axB.plot([ton, toff], [va, ve], color=C_MUTED, lw=1.0, ls="--", zorder=3)
    base_at = lambda x: va + (ve - va) * (x - ton) / (toff - ton)
    vpk, vh1 = float(cs0(tpk)), float(cs0(h1))
    axB.plot([tpk, tpk], [base_at(tpk), vpk], color=C_MUTED, lw=0.8, ls=":", zorder=3)
    axB.plot(tpk, vpk, marker="o", ms=5.5, mfc="white", mec="black", mew=1.3, zorder=5)
    axB.plot(h1, vh1, marker="o", ms=5.5, mfc=C_AMBER, mec="black", mew=0.9, zorder=5)
    yb = base_at(ton) - 0.075
    for xv, yv in ((h1, vh1), (tpk, base_at(tpk))):
        axB.plot([xv, xv], [yb, yv], color=C_AMBER, lw=0.8, ls=":", zorder=3)
    axB.annotate("", xy=(h1, yb), xytext=(tpk, yb), arrowprops=dict(arrowstyle="<|-|>", color=C_AMBER, lw=1.3, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=4)
    axB.text((h1 + tpk) / 2, yb - 0.012, f"Half-width {rep['base_halfwidth_ms']:.1f} ms", ha="center", va="top", fontsize=8, color=C_AMBER, weight="bold")
    for xv, lab in ((ton, "T onset"), (toff, "T offset")):
        axB.plot(xv, float(cs0(xv)), marker="|", ms=9, mew=1.4, color=C_TEXT, zorder=5)
        axB.text(xv, float(cs0(xv)) - 0.022, lab, ha="center", va="top", fontsize=7.6, color=C_TEXT)
    axB.annotate("T-wave peak", xy=(tpk, vpk), xytext=(tpk + 30, vpk + 0.05), fontsize=7.8, color=C_TEXT, arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.7))
    axB.annotate("Upslope half-maximum", xy=(h1, vh1), xytext=(x0 + 6, 0.19), fontsize=7.8, color=C_TEXT, arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.7))
    xb = ton + 0.78 * (toff - ton)
    axB.annotate("Baseline from T-wave onset to offset", xy=(xb, base_at(xb)), xytext=(xb - 14, base_at(ton) - 0.145), fontsize=7.6, color=C_TEXT, ha="center", arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.7))
    ylo = min(z["EO"][:, win].min(), b[win].min())
    yhi = max(z["EO"][:, win].max(), b[win].max())
    axB.set_xlim(x0, x1)
    axB.set_ylim(ylo - 0.175, yhi + 0.09)
    axB.set_xlabel("Time from R peak, ms", fontsize=9, color=C_TEXT)
    axB.set_ylabel("Amplitude, mV", fontsize=9, color=C_TEXT)
    axB.tick_params(labelsize=8.5, colors=C_TEXT)
    for s in ("top", "right"):
        axB.spines[s].set_visible(False)
    axB.text(-0.085, 1.045, "B", transform=axB.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
    axB.text(-0.02, 1.045, "Whole-beat editing, 12 levels", transform=axB.transAxes, fontsize=9.2, weight="bold", color=C_TEXT, va="bottom")

    cax = axB.inset_axes([0.05, 0.87, 0.12, 0.028])
    cb = plt.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0.5, 1.5)), cax=cax, orientation="horizontal")
    cb.set_ticks([0.5, 1.0, 1.5])
    cb.set_ticklabels(["0.50×", "1.00×", "1.50×"])
    cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.set_title("Editing level", fontsize=7.4, color=C_TEXT, pad=2.5)

    # ---- C & D: 1.30x whole-beat vs local ----
    C_O, C_B = "#D35400", "#2E86C1"
    k = int(np.flatnonzero(np.isclose(grid, C_LEVEL))[0])
    qoff, h2 = f["Qoff"], tl["h2"]
    cx0, cx1 = qoff - 10, x1
    tc = np.linspace(cx0, cx1, 900)
    yB = CubicSpline(t, z["EB"][k].astype(float))(tc)
    yO = CubicSpline(t, z["EO"][k].astype(float))(tc)
    d_uV = (z["EO"][k] - z["EB"][k]) * 1000
    yO10 = yB + 10 * (yO - yB)
    yl0, yl1 = min(yB.min(), yO10.min()) - 0.07, max(yB.max(), yO10.max()) + 0.13
    titles = {"x10": "1.30× level, whole-beat vs local, difference ×10", "x1": "1.30× level, whole-beat vs local, actual scale"}
    leg_o = {"x10": "Whole-beat editing, difference ×10", "x1": "Whole-beat editing"}
    for letter, mode, rect in (("C", "x10", [0.085, 0.046, 0.40, 0.264]), ("D", "x1", [0.585, 0.046, 0.40, 0.264])):
        mag = 10.0 if mode == "x10" else 1.0
        yOd = yB + mag * (yO - yB)
        axC = fig.add_axes(rect)
        axC.fill_between(tc, yB, yOd, color=C_O, alpha=0.28, lw=0, zorder=1)
        axC.plot(tc, yB, color=C_B, lw=1.7, zorder=3)
        axC.plot(tc, yOd, color=C_O, lw=1.5, zorder=4)
        for xv in (qoff, ton, tpk, h2):
            axC.axvline(xv, color=C_MUTED, lw=0.6, ls=":", zorder=0)
        for (xa, xb), lab in zip(((qoff, ton), (ton, tpk), (tpk, h2)), ("ST segment", "T upslope", "Upper T\ndownslope")):
            axC.text((xa + xb) / 2, yl1 - 0.01, lab, ha="center", va="top", fontsize=7.4, color=C_TEXT, linespacing=1.2, bbox=dict(fc="white", ec="none", pad=0.5))
        if mode == "x10":
            offs = {0: (0, -0.055), 1: (-42, 0.02), 2: (48, 0.0)}
            for j, (xa, xb) in enumerate(((qoff, ton), (ton, tpk), (tpk, h2))):
                m = (t > xa) & (t < xb)
                i = np.flatnonzero(m)[int(np.argmax(np.abs(d_uV[m])))]
                yv = float(CubicSpline(t, z["EB"][k].astype(float))(t[i])) + mag * (z["EO"][k, i] - z["EB"][k, i])
                dx, dy = offs[j]
                lab = f"{d_uV[i]:+.1f} µV".replace("-", "−")
                axC.annotate(lab, xy=(t[i], yv), xytext=(t[i] + dx, yv + dy), ha="center", fontsize=7.6, color=C_O, weight="bold", arrowprops=dict(arrowstyle="-", color=C_O, lw=0.7))
        else:
            axC.text(cx0 + 22, 0.20, f"Maximum difference {np.abs(d_uV).max():.1f} µV\ncurves overlap", ha="left", va="center", fontsize=7.6, color=C_MUTED, linespacing=1.25, bbox=dict(fc="white", ec="none", pad=0.5))
        axC.legend([Line2D([], [], color=C_B, lw=1.7), Line2D([], [], color=C_O, lw=1.5)], ["Local editing", leg_o[mode]], loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, handlelength=1.8, borderaxespad=0.2)
        axC.set_xlim(cx0, cx1)
        axC.set_ylim(yl0, yl1)
        axC.set_xlabel("Time from R peak, ms", fontsize=9, color=C_TEXT)
        if letter == "C":
            axC.set_ylabel("Amplitude, mV", fontsize=9, color=C_TEXT)
        axC.tick_params(labelsize=8.5, colors=C_TEXT)
        for s_ in ("top", "right"):
            axC.spines[s_].set_visible(False)
        axC.text(-0.17, 1.045, letter, transform=axC.transAxes, fontsize=13, weight="bold", color=C_TEXT, va="bottom")
        axC.text(-0.04, 1.045, titles[mode], transform=axC.transAxes, fontsize=9.0, weight="bold", color=C_TEXT, va="bottom")

    stem = out_dir / "Figure_1"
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
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Figure_1")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    z, rep = load_inputs(args.results_root)
    csv_p = export_csv(z, rep, args.out_dir)
    stem = render(z, rep, args.out_dir, save_tiff=args.tiff)
    print(f"Figure 1 saved -> {stem}.pdf / .png (+ {csv_p.name})")


if __name__ == "__main__":
    main()
