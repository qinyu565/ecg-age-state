#!/usr/bin/env python3
"""Reproduce Supplemental Figure S1: Selection of the five study samples.

Reads strictly aggregate JSON summaries under RESULTS_ROOT/ (zero individual-level files).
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


def _jval(path: Path, key: str):
    obj = json.loads(path.read_text(encoding="utf-8"))
    for part in key.split("/"):
        obj = obj[part]
    return obj


def _fmt(x) -> str:
    return format(int(x), ",") if float(x).is_integer() else str(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "figures/Figure_S1")
    ap.add_argument("--tiff", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    syn = args.results_root / "synthetic"
    inv = args.results_root / "invivo"

    runs = json.loads((syn / "single_lead_run_summaries.json").read_text(encoding="utf-8"))["CNN"]
    f9_repro = syn / "ptbxl_fold9_repro_12sl.json"
    f9_plat = syn / "ptbxl_fold9_platform.json"
    f10 = syn / "ptbxl_fold10_dose_grid.json"
    chap_c = syn / "chapman_confirm_v1.json"
    chap_g = syn / "chapman_dose_grid.json"

    ptb = [
        ("Development\nfolds 1–8", [f"All ECGs\n{_fmt(runs['age_II_all_s0']['n_train'])}", f"Healthy ECGs\n{_fmt(runs['age_II_healthy_s0']['n_train'])}"]),
        ("Exploratory\nfold 9", [f"All ECGs\n{_fmt(_jval(f9_repro, 'population/n_all_eval'))}", f"Healthy ECGs\n{_fmt(_jval(f9_repro, 'population/n_healthy_eval'))}", f"Healthy candidates\n{_fmt(_jval(f9_repro, 'population/n_perturbation_healthy'))}"]),
        ("Validation\nfold 10", [f"All ECGs\n{_fmt(_jval(f10, 'population/n_meta'))}", f"Edit eligible, all\n{_fmt(_jval(f10, 'population/n_perturbation_set'))}", f"Healthy candidates\n{_fmt(_jval(f10, 'population/n_healthy'))}"]),
        ("External validation\nrecord level", [f"Raw records\n{_fmt(_jval(chap_c, 'population/n_meta'))}", f"Beat quality passed\n{_fmt(_jval(chap_c, 'population/n_all_eval'))}", f"Healthy ECGs\n{_fmt(_jval(chap_c, 'population/n_healthy_eval'))}", f"Healthy candidates\n{_fmt(_jval(chap_c, 'population/n_perturbation_healthy'))}"]),
    ]
    for idx, src in [(1, f9_plat), (2, f10), (3, chap_g)]:
        n_ii = _fmt(_jval(src, "leads/II/exclusion/n_common"))
        n_v5 = _fmt(_jval(src, "leads/V5/exclusion/n_common"))
        ptb[idx][1].append(f"Passed all 12 levels\nII   {n_ii}\nV5   {n_v5}")

    rd_res, rd_edit = inv / "ecgrdvq_pilot_x2.json", inv / "ecgrdvq_synth_x2.json"
    dm_res, dm_inf, dm_syn = inv / "ecgdmmld_results.json", inv / "ecgdmmld_infer_qc.json", inv / "ecgdmmld_synth_qc.json"
    us_sum = inv / "usstdb_summary.json"
    us_demo = json.loads((inv / "supplement_tables_extra.json").read_text(encoding="utf-8"))["demographics"]["USSTDB"]

    drug_n = {d: int(_jval(rd_res, f"drug_cmax_summary/{d}/Lima/n")) for d in ("Dofetilide", "Ranolazine", "Verapamil HCL", "Quinidine Sulph")}
    dm = json.loads(dm_res.read_text(encoding="utf-8"))
    n_dof = dm["P1_single_agent"]["dofetilide_13h"]["models"]["Lima"]["n"]
    n_plc = dm["P4_placebo_diurnal"]["windows"]["afternoon_primary_6p5_7h"]["phys_d"]["RR"]["n"]
    n_mex = dm["P2_late_sodium_reversal"]["mexiletine_plus_dof"]["block3_peak_13h"]["n_paired_subj"]
    n_lid = dm["P2_late_sodium_reversal"]["lidocaine_plus_dof"]["block3_peak_13h"]["n_paired_subj"]
    n_mox = dm["P1_single_agent"]["moxifloxacin_alone_7h"]["models"]["Lima"]["n"]
    n_md = dm["P3_calcium_channel_block"]["moxi_dilt_12p5h_vs_placebo"]["phys_dd"]["QT"]["n"]

    iv = {
        "rdvq": {
            "trunk": [f"Participants {_fmt(_jval(rd_res, 'meta/n_subjects'))}\nECGs {_fmt(_jval(rd_res, 'meta/n_ecgs'))}", f"Valid median beats\n{_fmt(_jval(rd_res, 'meta/beat_ok'))} ECGs"],
            "analysis": [f"Analyzed at peak time\n(participants)\nDofetilide {drug_n['Dofetilide']}\nRanolazine {drug_n['Ranolazine']}\nVerapamil {drug_n['Verapamil HCL']}\nQuinidine {drug_n['Quinidine Sulph']}"],
            "expect": [f"−0.5 h baselines {_fmt(_jval(rd_res, 'meta/n_base_records'))}\nQualified {_fmt(_jval(rd_edit, 'gates/n_qualified'))}\n({_fmt(_jval(rd_edit, 'gates/n_subjects'))} participants)", f"Feasible edits (19/base)\n{_fmt(_jval(rd_edit, 'gates/n_feasible'))} of {_fmt(_jval(rd_edit, 'gates/n_slots'))}"],
        },
        "dmmld": {
            "trunk": [f"Participants {_fmt(_jval(dm_inf, 'n_subjects'))}\nECGs {_fmt(_jval(dm_inf, 'n_ecgs'))}", f"Valid median beats\n{_fmt(_jval(dm_inf, 'beat_ok'))} ECGs"],
            "analysis": [f"Analyzed per contrast\n(participants)\nDofetilide alone {n_dof}\nPlacebo {n_plc}\n+ Mexiletine {n_mex}\n+ Lidocaine {n_lid}\nMoxifloxacin alone {n_mox}\n+ Diltiazem {n_md}"],
            "expect": [f"−0.5 h baselines {_fmt(_jval(dm_syn, 'n_baseline_total'))}\nQualified {_fmt(_jval(dm_syn, 'n_qualified'))}\n({_fmt(_jval(dm_syn, 'n_subjects_qualified'))} participants)", f"Feasible edits (19/base)\n{_fmt(_jval(dm_syn, 'n_feasible'))} of {_fmt(_jval(dm_syn, 'n_slots'))}"],
        },
        "usstdb": [
            f"Available recordings\n{_fmt(us_demo['waveform_files'])}",
            f"In participant registry\n{_fmt(_jval(us_sum, 'n_total_rows'))}",
            f"Valid lead II\nmedian beats\n{_fmt(_jval(us_sum, 'n_beat_ok'))}",
            f"Paired pre/post\nparticipants: {us_demo['n']}\nMen {us_demo['men']} · women {us_demo['women']}\nSex unknown {us_demo['unknown']}",
            f"Complete T-wave\nmeasures: {_fmt(_jval(us_sum, 'multivariable_ols/n'))} pairs",
        ],
    }

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42})
    ink, line_c = "#222222", "#516875"
    fs, pad, gap = 7.4, 4.2, 13.5
    lh = fs * 1.18

    def render(H: float, W: float, fig) -> float:
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.set(xlim=(0, W), ylim=(0, H))
        Y = lambda t: H - t

        def put(xc, t, s, size, bold=False, ha="center"):
            ax.text(xc, Y(t), s, ha=ha, va="baseline", fontsize=size, weight="bold" if bold else "normal", color=ink)

        def arrow(xc, t0, t1):
            ax.annotate("", (xc, Y(t1)), (xc, Y(t0)), arrowprops=dict(arrowstyle="->", color=line_c, lw=0.8))

        def rule(x0, x1, t):
            ax.plot([x0, x1], [Y(t), Y(t)], color=line_c, lw=0.8, solid_capstyle="butt")

        def title(xc, t, text, size=8.5):
            for k, line in enumerate(text.split("\n")):
                put(xc, t + (k + 1) * size * 1.18, line, size, bold=True)
            return t + (text.count("\n") + 1) * size * 1.18 + 6

        def box_at(xc, t, s, tint):
            hh = (s.count("\n") + 1) * lh + 2 * pad
            fc = "#eaf3f6" if tint == "primary" else ("#f7f5ef" if tint == "aux" else "#f5f6f7")
            ec = "#88a4b0" if tint == "primary" else "#9caeb6"
            ax.text(xc, Y(t + hh / 2), s, ha="center", va="center", fontsize=fs, linespacing=1.18, color=ink, bbox=dict(boxstyle="round,pad=.28", fc=fc, ec=ec, lw=0.6))
            return t + hh

        def chain(xc, t, steps, last_tint="primary"):
            for j, s in enumerate(steps):
                if j:
                    arrow(xc, t + 1.0, t + gap - 1.0)
                    t += gap
                t = box_at(xc, t, s, last_tint if (last_tint and j == len(steps) - 1) else None)
            return t

        put(10, 14, "A  Cross-sectional cohorts (model training and primary synthetic editing)", 9.5, bold=True, ha="left")
        wa = (W - 20) / 4
        xa = [10 + (i + 0.5) * wa for i in range(4)]
        t_head = 37
        put(xa[1], t_head, "PTB-XL", 9.4, bold=True)
        put(xa[3], t_head, "Chapman", 9.4, bold=True)
        rule(16, 10 + 3 * wa - 6, t_head + 5)
        rule(10 + 3 * wa + 6, W - 16, t_head + 5)
        t_end_a = 0.0
        for i, (name, steps) in enumerate(ptb):
            t_end_a = max(t_end_a, chain(xa[i], title(xa[i], t_head + 12, name) + 3, steps))

        t_b = t_end_a + 26
        put(10, t_b, "B  In vivo perturbation cohorts (drug trials and squat exercise)", 9.5, bold=True, ha="left")
        gw = [184, 184, 118]
        gx = [10, 10 + gw[0] + 6, 10 + gw[0] + gw[1] + 12]
        names = ["ECGRDVQ\n5-period crossover trial", "ECGDMMLD\n5-period crossover trial", "USSTDB\n20-squat exercise"]
        t_start = max(title(gx[k] + gw[k] / 2, t_b + 12, names[k]) + 3 for k in range(3))
        t_end_b = 0.0
        for k, key in enumerate(("rdvq", "dmmld")):
            xc = gx[k] + gw[k] / 2
            xl, xr = gx[k] + gw[k] * 0.26, gx[k] + gw[k] * 0.75
            t = chain(xc, t_start, iv[key]["trunk"], last_tint=None)
            ax.plot([xc, xc], [Y(t + 1), Y(t + 8)], color=line_c, lw=0.8, solid_capstyle="butt")
            rule(xl, xr, t + 8)
            arrow(xl, t + 8, t + 17)
            arrow(xr, t + 8, t + 17)
            for xs, label, steps, lt in ((xl, "In vivo\nanalysis", iv[key]["analysis"], "primary"), (xr, "Baseline\nsynthetic edits", iv[key]["expect"], "aux")):
                t_end_b = max(t_end_b, chain(xs, title(xs, t + 17, label, 7.4) + 2, steps, last_tint=lt))
        t_end_b = max(t_end_b, chain(gx[2] + gw[2] / 2, t_start, iv["usstdb"], last_tint="primary"))
        return t_end_b + 12

    W = 7.2 * 72
    t_total = render(1000, W, plt.figure(figsize=(7.2, 1000 / 72)))
    plt.close("all")
    fig = plt.figure(figsize=(7.2, t_total / 72), facecolor="white")
    render(t_total, W, fig)

    stem = args.out_dir / "Figure_S1"
    fig.savefig(f"{stem}.pdf", dpi=400)
    fig.savefig(f"{stem}.png", dpi=400)
    if args.tiff:
        fig.savefig(f"{stem}.tiff", dpi=400, facecolor="white")
        with Image.open(f"{stem}.tiff") as im:
            im.convert("RGB").save(f"{stem}.tiff", compression="tiff_lzw", dpi=(400, 400))
    plt.close(fig)
    print(f"Figure S1 saved -> {stem}.pdf / .png")


if __name__ == "__main__":
    main()
