#!/usr/bin/env python3
"""In-vivo statistical evaluation for ECGRDVQ & ECGDMMLD crossover trials (Tables 3, 4, S7, S9).

Computes from trial predictions and baseline synthetic edit predictions:
  - Triplicate-averaged Δ (vs own -0.5 h baseline) and placebo-corrected ΔΔ
  - Placebo time-of-day trajectories (own baseline & other-period baseline), cross-period and
    within-visit replicate SDs, and 24-hour TOST equivalence (+/-1.0 y, 90% CI)
  - Locked ECGDMMLD 4-endpoint primary Holm family (configs/ecgdmmld_protocol_locked.json)
  - Single-agent dofetilide peaks vs matched baseline synthetic JT expectations
  - Late-sodium co-administration contrasts (mexiletine/lidocaine + dofetilide vs dofetilide & placebo)
  - Within-participant demeaned regressions (500 participant-clustered bootstrap resamples)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_age_state.models import SINGLE_LEAD_GROUPS
from ecg_age_state.paths import CONFIGS_ROOT, OUTPUTS_ROOT
from ecg_age_state.stats_utils import (
    bootstrap_mean_ci,
    holm_adjust,
    tost_equivalence,
    within_subject_regression,
)

PHYS_COLS = [
    "RR", "PR", "QRS", "QT", "JT", "JTPEAK", "TPEAKTEND",
    "Twave_amplitude", "II_t_amp", "II_s2_ms", "V5_s2_ms",
]


def _triplicate_and_deltas(df: pd.DataFrame, arm_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.rename(columns={arm_col: "ARM"}).copy()
    if "pred_SB8" not in d.columns:
        d["pred_SB8"] = d[[f"pred_{g}" for g in SINGLE_LEAD_GROUPS]].mean(axis=1)
    cols = [c for c in d.columns if c.startswith("pred_")] + [c for c in PHYS_COLS if c in d.columns]
    tri = d.groupby(["RANDID", "ARM", "TPT"], as_index=False)[cols].mean(numeric_only=True)
    base = tri[tri["TPT"] == -0.5].set_index(["RANDID", "ARM"])[cols]
    post = tri[tri["TPT"] > 0].copy()
    k1 = post.set_index(["RANDID", "ARM"]).index
    for c in cols:
        post["d_" + c] = post[c].to_numpy() - k1.map(base[c]).to_numpy()
    pl = post[post["ARM"] == "Placebo"].set_index(["RANDID", "TPT"])[["d_" + c for c in cols]]
    k2 = post.set_index(["RANDID", "TPT"]).index
    for c in cols:
        post["dd_" + c] = post["d_" + c].to_numpy() - k2.map(pl["d_" + c]).to_numpy()
    return tri, post


def _placebo_summary(raw: pd.DataFrame, tri: pd.DataFrame, post: pd.DataFrame, arm_col: str, aft_prim: list[float], aft_full: list[float]) -> dict[str, object]:
    raw_r = raw.rename(columns={arm_col: "ARM"})
    if "pred_SB8" not in raw_r.columns:
        raw_r["pred_SB8"] = raw_r[[f"pred_{g}" for g in SINGLE_LEAD_GROUPS]].mean(axis=1)
    arms = [a for a in tri["ARM"].unique() if a != "Placebo"]
    base = tri[tri["TPT"] == -0.5].pivot_table(index="RANDID", columns="ARM", values=["pred_Lima", "pred_SB8"])
    pl = tri[(tri["ARM"] == "Placebo") & (tri["TPT"] > 0)].pivot_table(index="RANDID", columns="TPT", values=["pred_Lima", "pred_SB8"])

    out: dict[str, object] = {}
    for m in ("pred_Lima", "pred_SB8"):
        bm = base[m]
        own, other = bm["Placebo"], bm[arms].mean(axis=1, skipna=True)
        rep_sd = raw_r.groupby(["RANDID", "ARM", "TPT"])[m].std(ddof=1)
        curve = {}
        for tp in sorted(pl[m].columns):
            curve[str(float(tp))] = {
                "own": bootstrap_mean_ci((pl[m][tp] - own).dropna()),
                "other_period": bootstrap_mean_ci((pl[m][tp] - other).dropna()),
            }
        h24_own = (pl[m][24.0] - own).dropna() if 24.0 in pl[m].columns else pd.Series(dtype=float)
        out[m] = {
            "baseline_offset_placebo_minus_other": bootstrap_mean_ci((own - other).dropna()),
            "day_to_day_sd_median": float(bm.std(axis=1).median()),
            "within_visit_replicate_sd_median": float(rep_sd.median()),
            "afternoon_primary": {
                "own": bootstrap_mean_ci((pl[m][aft_prim].mean(axis=1) - own).dropna()),
                "other_period": bootstrap_mean_ci((pl[m][aft_prim].mean(axis=1) - other).dropna()),
            },
            "afternoon_full": {
                "own": bootstrap_mean_ci((pl[m][aft_full].mean(axis=1) - own).dropna()),
                "other_period": bootstrap_mean_ci((pl[m][aft_full].mean(axis=1) - other).dropna()),
            },
            "h24": {
                "own": bootstrap_mean_ci(h24_own),
                "other_period": bootstrap_mean_ci((pl[m][24.0] - other).dropna()) if 24.0 in pl[m].columns else None,
                "tost_1y": tost_equivalence(h24_own.to_numpy(), margin=1.0) if len(h24_own) >= 3 else None,
            },
            "curve": curve,
        }

    # Within-participant placebo regression on RR, PR, JT (<24 h)
    p_sub = post[(post["ARM"] == "Placebo") & (post["TPT"] < 24.0)].dropna(subset=["d_RR", "d_PR", "d_JT", "d_pred_Lima", "d_pred_SB8"])
    X = np.column_stack([-p_sub["d_RR"].to_numpy() / 10.0, p_sub["d_PR"].to_numpy() / 10.0, p_sub["d_JT"].to_numpy() / 10.0])
    out["interval_regression"] = {
        m: within_subject_regression(X, p_sub["d_" + m].to_numpy(), p_sub["RANDID"].to_numpy(), n_boot=500, seed=42)
        for m in ("pred_Lima", "pred_SB8")
    }
    return out


def _interp_synth_jt(edit_df: pd.DataFrame, observed_dd_jt: pd.Series) -> pd.Series:
    """Participant-level linear interpolation of baseline synthetic JT response (-45 to +78 ms)."""
    base = edit_df[edit_df["kind"] == "base"].groupby(["RANDID", "EGREFID"])["pred_Lima"].mean()
    jt_rows = edit_df[edit_df["kind"].isin(["base", "JT"])].copy()
    jt_rows["delta_lima"] = jt_rows["pred_Lima"] - jt_rows.set_index(["RANDID", "EGREFID"]).index.map(base)
    by_subj = jt_rows.groupby(["RANDID", "dose"])["delta_lima"].mean().unstack()
    out = {}
    for sid, djt in observed_dd_jt.items():
        if sid not in by_subj.index or not np.isfinite(djt):
            continue
        row = by_subj.loc[sid].dropna()
        xs, ys = row.index.to_numpy(dtype=float), row.to_numpy(dtype=float)
        if xs.min() <= djt <= xs.max():
            out[sid] = float(np.interp(djt, xs, ys))
    return pd.Series(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trial", choices=("ecgrdvq", "ecgdmmld"), required=True)
    ap.add_argument("--pred-csv", type=Path, required=True)
    ap.add_argument("--synth-csv", type=Path, default=None, help="Optional baseline_edit_predictions.csv")
    ap.add_argument("--protocol-json", type=Path, default=CONFIGS_ROOT / "ecgdmmld_protocol_locked.json")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    arm_col = "EXTRT" if args.trial == "ecgrdvq" else "TRTA"
    raw = pd.read_csv(args.pred_csv)
    tri, post = _triplicate_and_deltas(raw, arm_col)

    aft_prim = [6.0, 7.0] if args.trial == "ecgrdvq" else [6.5, 7.0]
    aft_full = [6.0, 7.0, 8.0] if args.trial == "ecgrdvq" else [6.5, 7.0, 7.5, 8.0]
    dof_tp = 2.5 if args.trial == "ecgrdvq" else 13.0

    results: dict[str, object] = {
        "trial": args.trial,
        "placebo": _placebo_summary(raw, tri, post, arm_col, aft_prim, aft_full),
    }

    dof = post[(post["ARM"] == "Dofetilide") & (post["TPT"] == dof_tp)].set_index("RANDID")
    results["dofetilide_peak"] = {
        "tpt_h": dof_tp,
        "Lima": bootstrap_mean_ci(dof["dd_pred_Lima"]),
        "SB8": bootstrap_mean_ci(dof["dd_pred_SB8"]),
        "Lima_minus_SB8": bootstrap_mean_ci(dof["dd_pred_Lima"] - dof["dd_pred_SB8"]),
        "dd_JT_ms": float(dof["dd_JT"].mean()),
    }

    if args.synth_csv and args.synth_csv.is_file():
        edit_df = pd.read_csv(args.synth_csv)
        if args.trial == "ecgrdvq":
            base_m = edit_df[edit_df["kind"] == "base"].groupby(["RANDID", "EGREFID"])["pred_Lima"].mean()
            jt78 = edit_df[(edit_df["kind"] == "JT") & (edit_df["dose"] == 78.0)].copy()
            jt78["delta"] = jt78["pred_Lima"] - jt78.set_index(["RANDID", "EGREFID"]).index.map(base_m)
            syn_s = jt78.groupby("RANDID")["delta"].mean()
        else:
            syn_s = _interp_synth_jt(edit_df, dof["dd_JT"])
        paired = pd.DataFrame({"obs": dof["dd_pred_Lima"], "syn": syn_s}).dropna()
        results["dofetilide_peak"]["synthetic_JT_expected"] = bootstrap_mean_ci(paired["syn"])
        results["dofetilide_peak"]["obs_minus_synthetic_JT"] = bootstrap_mean_ci(paired["obs"] - paired["syn"])

    if args.trial == "ecgdmmld":
        # Late-sodium combination contrasts at 13.0 h peak and locked 12-13.5 h window
        late_out = {}
        for label, tps in (("peak_13h", [13.0]), ("window_12_13p5h", [12.0, 12.5, 13.0, 13.5])):
            win = post[post["TPT"].isin(tps)].groupby(["RANDID", "ARM"])[["dd_pred_Lima", "dd_pred_SB8", "dd_JT"]].mean()
            piv_l = win["dd_pred_Lima"].unstack()
            piv_s = win["dd_pred_SB8"].unstack()
            piv_jt = win["dd_JT"].unstack()
            late_out[label] = {}
            for cname, arm_name in (("mexi_minus_dof", "Mexiletine + Dofetilide"), ("lido_minus_dof", "Lidocaine + Dofetilide")):
                if arm_name in piv_s.columns and "Dofetilide" in piv_s.columns:
                    late_out[label][cname] = {
                        "Lima": bootstrap_mean_ci((piv_l[arm_name] - piv_l["Dofetilide"]).dropna()),
                        "SB8": bootstrap_mean_ci((piv_s[arm_name] - piv_s["Dofetilide"]).dropna()),
                        "dd_JT_ms": float((piv_jt[arm_name] - piv_jt["Dofetilide"]).dropna().mean()),
                    }
        results["late_sodium_contrasts"] = late_out

        # Within-participant active drug regression (<24 h)
        act = post[(post["ARM"] != "Placebo") & (post["TPT"] < 24.0)].dropna(
            subset=["dd_RR", "dd_PR", "dd_JT", "dd_Twave_amplitude", "dd_II_s2_ms", "dd_pred_Lima", "dd_pred_SB8"]
        )
        X_act = np.column_stack(
            [
                -act["dd_RR"].to_numpy() / 10.0,
                act["dd_PR"].to_numpy() / 10.0,
                act["dd_JT"].to_numpy() / 10.0,
                -act["dd_Twave_amplitude"].to_numpy() / 100.0,
                act["dd_II_s2_ms"].to_numpy() / 10.0,
            ]
        )
        results["active_drug_regression"] = {
            m: within_subject_regression(X_act, act["dd_" + m].to_numpy(), act["RANDID"].to_numpy(), n_boot=500, seed=42)
            for m in ("pred_Lima", "pred_SB8")
        }

        # Locked 4-endpoint primary Holm family
        p_raw = [
            results["dofetilide_peak"]["SB8"]["p_t"],
            results["dofetilide_peak"]["Lima_minus_SB8"]["p_t"],
            results["dofetilide_peak"].get("obs_minus_synthetic_JT", {}).get("p_t"),
            results["placebo"]["pred_Lima"]["afternoon_primary"]["own"]["p_t"],
        ]
        if all(p is not None for p in p_raw):
            p_holm = holm_adjust(p_raw)
            results["locked_primary_holm_family"] = {
                "endpoints": ["dof_13h_SB8", "dof_13h_Lima_minus_SB8", "dof_13h_obs_minus_synth_JT", "placebo_6p5_7h_Lima"],
                "p_raw": p_raw,
                "p_holm": p_holm,
                "all_passed_alpha_0p05": bool(all(p < 0.05 for p in p_holm)),
            }

    out_path = args.out_json or (OUTPUTS_ROOT / "invivo" / args.trial / f"{args.trial}_stats.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.trial}] Saved statistical summary -> {out_path}")


if __name__ == "__main__":
    main()
