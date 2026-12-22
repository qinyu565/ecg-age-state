#!/usr/bin/env python3
"""Build key manuscript summary tables (Tables 2-4 and key supplemental checks) directly from RESULTS_ROOT.

Outputs clean Markdown and CSV verification summaries under OUTPUTS_ROOT/tables/ so reviewers
can cross-check every published headline number against the underlying aggregate JSON files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_age_state.paths import OUTPUTS_ROOT, RESULTS_ROOT


def _fmt_ci(m: float, lo: float, hi: float, d: int = 2, sign: bool = False) -> str:
    fmt = f"+.{d}f" if sign else f".{d}f"
    return f"{format(m, fmt)} ({format(lo, fmt)} to {format(hi, fmt)})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTPUTS_ROOT / "tables")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    syn = args.results_root / "synthetic"
    inv = args.results_root / "invivo"
    dis = args.results_root / "dissection"

    # ---- Table 2: Synthetic dose-response slopes (16 single-lead settings + public 12-lead) ----
    g_ptb = json.loads((syn / "ptbxl_fold10_dose_grid.json").read_text(encoding="utf-8"))
    g_chp = json.loads((syn / "chapman_dose_grid.json").read_text(encoding="utf-8"))
    lima_hw = json.loads((syn / "lima_halfwidth_x2_combined.json").read_text(encoding="utf-8"))
    lima_jt = json.loads((syn / "lima_jt_x2_combined.json").read_text(encoding="utf-8"))

    t2_rows = []
    for lead in ("II", "V5"):
        for arch in ("CNN", "ResNet"):
            for meth, m_lbl in (("O", "Whole-beat"), ("B", "Local")):
                for pop, p_lbl in (("all", "All"), ("healthy", "Healthy")):
                    k = f"{arch}_{meth}_{pop}"
                    sp = g_ptb["leads"][lead]["common"]["shape"][k]["S13_slope"]
                    sc = g_chp["leads"][lead]["common"]["shape"][k]["S13_slope"]
                    t2_rows.append(
                        {
                            "Setting": f"{lead} / {arch} / {m_lbl} / {p_lbl}",
                            "PTB_XL_slope_95CI": _fmt_ci(sp["mean"], sp["ci95"][0], sp["ci95"][1]),
                            "PTB_XL_pos_pct": round(100 * sp["frac_positive"], 1),
                            "Chapman_slope_95CI": _fmt_ci(sc["mean"], sc["ci95"][0], sc["ci95"][1]),
                            "Chapman_pos_pct": round(100 * sc["frac_positive"], 1),
                        }
                    )

    for label, src, key in [
        ("Lima 12-lead sync half-width (lead II ref)", lima_hw, "S13"),
        ("Lima 12-lead uniform JT stretch (lead II ref)", lima_jt, "M4"),
    ]:
        sp = src["cohorts"]["fold10"]["anchors"]["II"]["curve"][key]
        sc = src["cohorts"]["chapman"]["anchors"]["II"]["curve"][key]
        t2_rows.append(
            {
                "Setting": label,
                "PTB_XL_slope_95CI": _fmt_ci(sp["mean"], sp["ci"][0], sp["ci"][1]),
                "PTB_XL_pos_pct": round(100 * sp["prop_pos"], 1),
                "Chapman_slope_95CI": _fmt_ci(sc["mean"], sc["ci"][0], sc["ci"][1]),
                "Chapman_pos_pct": round(100 * sc["prop_pos"], 1),
            }
        )
    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(args.out_dir / "Table_2_synthetic_slopes.csv", index=False)

    # ---- Tables 3 & 4: In vivo perturbations & dissection headline audit ----
    inv_rec = json.loads((inv / "invivo_recompute.json").read_text(encoding="utf-8"))
    dmm_res = json.loads((inv / "ecgdmmld_results.json").read_text(encoding="utf-8"))
    swap = json.loads((dis / "segment_swap_results.json").read_text(encoding="utf-8"))
    deep = json.loads((dis / "mechanism_deepdive.json").read_text(encoding="utf-8"))

    pl_r = inv_rec["placebo"]["ECGRDVQ"]["pred_Lima"]["afternoon_primary"]["own"]
    pl_d = inv_rec["placebo"]["ECGDMMLD"]["pred_Lima"]["afternoon_primary"]["own"]
    dm_lima = inv_rec["dofetilide_peak"]["ECGDMMLD"]["models"]["Lima"]
    dm_sb8 = inv_rec["dofetilide_peak"]["ECGDMMLD"]["models"]["SB8"]
    dm_diff = dmm_res["P1_single_agent"]["dofetilide_13h"]["lima_minus_singlebeat"]
    dm_syn = dmm_res["P1_single_agent"]["dofetilide_13h"]["lima_vs_synth_JT_interp"]
    ls12_m = inv_rec["late_sodium"]["12-13.5h"]["Mexiletine + Dofetilide"]["pred_SB8"]["combo_minus_dof_alone"]
    ls12_l = inv_rec["late_sodium"]["12-13.5h"]["Lidocaine + Dofetilide"]["pred_SB8"]["combo_minus_dof_alone"]
    uss = inv_rec["usstdb"]
    b3 = deep["usstdb_deepdive"]["coarse_3block"]["II_four"]["shapley"]
    sh_m = swap["ecgdmmld"]["baseline_adjusted_13h"]["Mexiletine_combo_minus_Dof_alone"]["SB8"]
    sh_l = swap["ecgdmmld"]["baseline_adjusted_13h"]["Lidocaine_combo_minus_Dof_alone"]["SB8"]
    cf_m = deep["ecgdmmld_twave_deepdive"]["MexiCombo_vs_Dof_13h"]["shape_time_no_amp"]["SB8"]
    cf_l = deep["ecgdmmld_twave_deepdive"]["LidoCombo_vs_Dof_13h"]["shape_time_no_amp"]["SB8"]

    # Paired amplitude-matched lead V5 waveform differences (each arm vs its own paired placebo)
    beats = np.load(args.results_root / "figure_inputs/fig6d_mean_beats.npz")
    t_ms = beats["t_ms"].astype(float)
    m_up = (t_ms >= 164.0) & (t_ms <= 260.0)
    i_304 = int(np.argmin(np.abs(t_ms - 304.0)))
    diff_mx = beats["Mexi_cb_v5"] - beats["Mexi_pl_v5"]
    diff_ld = beats["Lido_cb_v5"] - beats["Lido_pl_v5"]
    mx_up = float(diff_mx[m_up].max())
    mx_dn = float(diff_mx[i_304])
    ld_up = float(diff_ld[m_up].max())
    ld_dn = float(diff_ld[i_304])

    t34_rows = [
        ("Placebo afternoon drift, ECGRDVQ discovery (6-7 h, 12-lead)", pl_r["n"], _fmt_ci(pl_r["mean"], pl_r["lo"], pl_r["hi"], sign=True), "years"),
        ("Placebo afternoon drift, ECGDMMLD locked primary (6.5-7.0 h, 12-lead)", pl_d["n"], _fmt_ci(pl_d["mean"], pl_d["lo"], pl_d["hi"], sign=True), "years"),
        ("USSTDB squats, 4-model mean (lead II)", uss["four"]["n"], _fmt_ci(uss["four"]["mean"], uss["four"]["lo"], uss["four"]["hi"], sign=True), "years"),
        ("USSTDB squats, all-ECG models", uss["all2"]["n"], _fmt_ci(uss["all2"]["mean"], uss["all2"]["lo"], uss["all2"]["hi"], sign=True), "years"),
        ("USSTDB squats, healthy-only models", uss["healthy2"]["n"], _fmt_ci(uss["healthy2"]["mean"], uss["healthy2"]["lo"], uss["healthy2"]["hi"], sign=True), "years"),
        ("USSTDB 3-block Shapley: Atrial/P-PR", b3["Atrial_PR[-400,-48]"]["n"], _fmt_ci(b3["Atrial_PR[-400,-48]"]["mean"], b3["Atrial_PR[-400,-48]"]["lo"], b3["Atrial_PR[-400,-48]"]["hi"], sign=True), "years"),
        ("USSTDB 3-block Shapley: QRS-ST", b3["QRS_ST[-48,+156]"]["n"], _fmt_ci(b3["QRS_ST[-48,+156]"]["mean"], b3["QRS_ST[-48,+156]"]["lo"], b3["QRS_ST[-48,+156]"]["hi"], sign=True), "years"),
        ("USSTDB 3-block Shapley: T wave & tail", b3["T_and_Tail[+156,+596]"]["n"], _fmt_ci(b3["T_and_Tail[+156,+596]"]["mean"], b3["T_and_Tail[+156,+596]"]["lo"], b3["T_and_Tail[+156,+596]"]["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h dofetilide (12-lead observed, component)", dm_lima["n"], _fmt_ci(dm_lima["mean"], dm_lima["lo"], dm_lima["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h dofetilide locked primary (SB8 observed)", dm_sb8["n"], _fmt_ci(dm_sb8["mean"], dm_sb8["lo"], dm_sb8["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h dofetilide locked primary (12-lead minus SB8)", dm_diff["n"], _fmt_ci(dm_diff["mean"], dm_diff["ci"][0], dm_diff["ci"][1], sign=True), "years"),
        ("ECGDMMLD 13.0 h dofetilide locked primary (12-lead obs minus synth JT)", dm_lima["n"], _fmt_ci(dm_syn["obs_minus_syn"]["mean"], dm_syn["obs_minus_syn"]["ci"][0], dm_syn["obs_minus_syn"]["ci"][1], sign=True), "years"),
        ("ECGDMMLD 12.0-13.5 h prespecified secondary: Mexi+Dof - Dof (SB8)", ls12_m["n"], _fmt_ci(ls12_m["mean"], ls12_m["lo"], ls12_m["hi"], sign=True), "years"),
        ("ECGDMMLD 12.0-13.5 h prespecified secondary: Lido+Dof - Dof (SB8)", ls12_l["n"], _fmt_ci(ls12_l["mean"], ls12_l["lo"], ls12_l["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h exploratory peak: Mexi+Dof - Dof (SB8 total)", sh_m["total"]["n"], _fmt_ci(sh_m["total"]["mean"], sh_m["total"]["lo"], sh_m["total"]["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h exploratory peak: Mexi+Dof - Dof (SB8 T-wave Shapley)", sh_m["shapley"]["T_wave"]["n"], _fmt_ci(sh_m["shapley"]["T_wave"]["mean"], sh_m["shapley"]["T_wave"]["lo"], sh_m["shapley"]["T_wave"]["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h exploratory peak: Lido+Dof - Dof (SB8 total)", sh_l["total"]["n"], _fmt_ci(sh_l["total"]["mean"], sh_l["total"]["lo"], sh_l["total"]["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h exploratory peak: Lido+Dof - Dof (SB8 T-wave Shapley)", sh_l["shapley"]["T_wave"]["n"], _fmt_ci(sh_l["shapley"]["T_wave"]["mean"], sh_l["shapley"]["T_wave"]["lo"], sh_l["shapley"]["T_wave"]["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h T-wave amp-matched swap vs Dof (Mexi)", cf_m["n"], _fmt_ci(cf_m["mean"], cf_m["lo"], cf_m["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h T-wave amp-matched swap vs Dof (Lido)", cf_l["n"], _fmt_ci(cf_l["mean"], cf_l["lo"], cf_l["hi"], sign=True), "years"),
        ("ECGDMMLD 13.0 h paired V5 overlay vs own placebo (Mexi: upslope / 304 ms downslope)", 19, f"{mx_up:+.3f} / {mx_dn:+.3f}", "mV"),
        ("ECGDMMLD 13.0 h paired V5 overlay vs own placebo (Lido: upslope / 304 ms downslope)", 18, f"{ld_up:+.3f} / {ld_dn:+.3f}", "mV"),
    ]
    df_t34 = pd.DataFrame(t34_rows, columns=["Endpoint", "n", "Estimate_95CI", "Unit"])
    df_t34.to_csv(args.out_dir / "Tables_3_4_invivo_and_dissection.csv", index=False)

    md_lines = [
        "# Manuscript Numerical Verification Summary",
        "",
        "Generated directly from sanitized aggregate JSON summaries under `results/`.",
        "",
        "## Table 2: Synthetic Dose-Response Slopes (years / 10 ms)",
        "",
        "| Setting | PTB-XL Primary Slope (95% CI) | PTB-XL Positive (%) | Chapman Primary Slope (95% CI) | Chapman Positive (%) |",
        "| --- | --- | ---: | --- | ---: |",
    ]
    for _, r in df_t2.iterrows():
        md_lines.append(f"| {r['Setting']} | {r['PTB_XL_slope_95CI']} | {r['PTB_XL_pos_pct']:.1f} | {r['Chapman_slope_95CI']} | {r['Chapman_pos_pct']:.1f} |")
    md_lines += [
        "",
        "## Tables 3 & 4: Selected In Vivo Perturbation and Counterfactual Dissection Checks",
        "",
        "| Endpoint | n | Estimate (95% CI) | Unit |",
        "| --- | ---: | --- | --- |",
    ]
    for _, r in df_t34.iterrows():
        md_lines.append(f"| {r['Endpoint']} | {r['n']} | {r['Estimate_95CI']} | {r['Unit']} |")

    md_path = args.out_dir / "manuscript_tables_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Summary tables saved -> {args.out_dir}")


if __name__ == "__main__":
    main()
