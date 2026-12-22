#!/usr/bin/env python3
"""One-command reproduction of ALL manuscript figures (Graphic Abstract, Figures 1-6,
Figures S1-S3) and summary tables directly from the sanitized aggregate results in `results/`.

Usage:
  python scripts/06_figures_and_tables/reproduce_all_figures.py
  python scripts/06_figures_and_tables/reproduce_all_figures.py --tiff
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    ("Graphic Abstract", HERE / "plot_graphic_abstract.py"),
    ("Figure 1", HERE / "plot_figure1.py"),
    ("Figure 2", HERE / "plot_figure2.py"),
    ("Figure 3", HERE / "plot_figure3.py"),
    ("Figure 4", HERE / "plot_figure4.py"),
    ("Figure 5", HERE / "plot_figure5.py"),
    ("Figure 6", HERE / "plot_figure6.py"),
    ("Figure S1", HERE / "plot_figure_s1.py"),
    ("Figure S2", HERE / "plot_figure_s2.py"),
    ("Figure S3", HERE / "plot_figure_s3.py"),
    ("Summary Tables", HERE / "build_summary_tables.py"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--out-root", type=Path, default=OUTPUTS_ROOT)
    ap.add_argument(
        "--tiff",
        action="store_true",
        help="Also export LZW TIFFs alongside PDF/PNG (600 DPI for Graphic Abstract/Figures 1-6; 400 DPI for Figures S1-S3).",
    )
    args = ap.parse_args()

    t0 = time.time()
    for label, script in SCRIPTS:
        cmd = [sys.executable, str(script), "--results-root", str(args.results_root)]
        if script.name == "build_summary_tables.py":
            cmd += ["--out-dir", str(args.out_root / "tables")]
        else:
            folder = label.replace(" ", "_")
            cmd += ["--out-dir", str(args.out_root / "figures" / folder)]
            if args.tiff:
                cmd.append("--tiff")
        res = subprocess.run(cmd, check=True, text=True, capture_output=True)
        print(f"[OK] {label:16s} -> {res.stdout.strip()}")

    print(f"\nAll 10 figures and summary tables reproduced in {time.time() - t0:.1f} s under {args.out_root}")


if __name__ == "__main__":
    main()
