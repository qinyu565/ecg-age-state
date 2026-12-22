"""Controlled millisecond-resolution synthetic ECG waveform editors.

Implements every synthetic perturbation used across the manuscript and Supplemental Material:
  1. Single-lead median-beat T-wave upslope half-width editing:
     - Whole-beat monotone piecewise cubic Hermite interpolation (`edit_halfwidth_whole_beat`)
     - Local cubic-easing displacement (`edit_halfwidth_local`, zero outside T-wave upslope)
     - Dose-matched local editing (`match_local_halfwidth`)
  2. Single-lead median-beat uniform full-JT & interval/amplitude perturbation (`perturb_median_beat`)
  3. Exploratory 3-segment JT duration editing with tail compression or rigid tail translation
     (`edit_three_segment_jt`)
  4. Raw 10-second 500 Hz beat-by-beat synchronous 12-lead editing for the public Lima model:
     - Synchronous upslope half-width editing (`edit_raw10s_halfwidth`)
     - Synchronous uniform full-JT stretching with >=20 ms TP feasibility guard (`edit_raw10s_jt`)
  5. Baseline synthetic edits for 1000 Hz drug-trial ECGs (19 conditions: JT, JT+Tamp, Tamp, PR, RR).
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .beat_extraction import T_MS
from .delineation import measure_t_line

# 12 nonzero upslope half-width scaling levels + 1.00x neutral control
HALFWIDTH_GRID_12 = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.05, 1.10, 1.20, 1.30, 1.40, 1.50]
HALFWIDTH_PRIMARY_8 = [0.70, 0.80, 0.90, 0.95, 1.05, 1.10, 1.20, 1.30]
HALFWIDTH_CENTER_4 = [0.90, 0.95, 1.05, 1.10]

# 9 uniform full-JT stretching levels (ms)
JT_GRID_9 = [-45.0, -33.75, -22.5, -11.25, 0.0, 11.25, 22.5, 33.75, 45.0]
JT_PRIMARY_4 = [-22.5, -11.25, 11.25, 22.5]

# 19 baseline synthetic conditions for ECGRDVQ & ECGDMMLD drug trials
DRUG_BASELINE_EDITS = (
    [("base", 0.0)]
    + [("JT", d) for d in (-45.0, -22.5, 22.5, 45.0, 78.0)]
    + [("JTT", 78.0)]  # +78 ms JT + 0.7x T-wave amplitude
    + [("TAMP", s) for s in (0.6, 0.8, 1.2)]
    + [("PR", d) for d in (-20.0, -10.0, 10.0, 20.0)]
    + [("RR", d) for d in (-150.0, -75.0, 75.0, 150.0, 225.0)]
)


class InfeasibleEditError(ValueError):
    """Raised when a requested perturbation violates monotonicity or segment-compression limits."""


def _check_monotone(knots: list[float]) -> None:
    if not all(a < b for a, b in zip(knots[:-1], knots[1:])):
        raise InfeasibleEditError(f"Non-monotone knots: {knots}")


def smooth_window_mask(t: np.ndarray, a: float, e: float, ramp_ms: float = 8.0) -> np.ndarray:
    """Raised-cosine window smoothly rising from 0 at `a` and falling to 0 at `e`."""
    m = np.clip(np.minimum(t - a, e - t) / ramp_ms, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * m)


# ------------------------------------------------------------------ 1. Single-lead half-width editors
def t_segment_min_ratio(f: dict[str, float], m: dict[str, float], w: float, side: str = "up") -> float:
    """Minimum new/original length ratio across the 4 T-wave subsegments [Ton,h1,tpk,h2,Toff]."""
    ton, toff, tpk, h1, h2 = f["Ton"], f["Toff"], m["tpk"], m["h1"], m["h2"]
    n1 = tpk - (tpk - h1) * w if side in ("both", "up") else h1
    n2 = tpk + (h2 - tpk) * w if side in ("both", "down") else h2
    ratios = [
        sn / so
        for sn, so in zip(
            (n1 - ton, tpk - n1, n2 - tpk, toff - n2),
            (h1 - ton, tpk - h1, h2 - tpk, toff - h2),
        )
    ]
    return float(min(ratios))


def edit_halfwidth_whole_beat(
    beat_1d: np.ndarray,
    f: dict[str, float],
    m: dict[str, float],
    w: float,
    side: str = "up",
    t_ms: np.ndarray = T_MS,
) -> np.ndarray:
    """Whole-beat monotone PCHIP time warp scaling T-wave half-width by factor `w`."""
    ton, toff, tpk, h1, h2 = f["Ton"], f["Toff"], m["tpk"], m["h1"], m["h2"]
    if h1 - ton < 4.0 or toff - h2 < 4.0:
        raise InfeasibleEditError("Half-maximum point too close to T onset or T offset.")
    if t_segment_min_ratio(f, m, w, side=side) < 0.3:
        raise InfeasibleEditError("Subsegment compressed below 0.3x original length.")
    n1 = tpk - (tpk - h1) * w if side in ("both", "up") else h1
    n2 = tpk + (h2 - tpk) * w if side in ("both", "down") else h2
    fixed = [float(t_ms[0]), f["Pon"], f["Poff"], f["Qon"], 0.0, f["Qoff"], ton]
    old = fixed + [h1, tpk, h2, toff, float(t_ms[-1])]
    new = fixed + [n1, tpk, n2, toff, float(t_ms[-1])]
    _check_monotone(old)
    _check_monotone(new)
    inv = PchipInterpolator(new, old)
    return CubicSpline(t_ms, np.asarray(beat_1d, dtype=np.float64))(inv(t_ms))


def _smoothstep_displacement(t_ms: np.ndarray, knots: list[float], shifts: list[float]) -> np.ndarray:
    k = np.asarray(knots, dtype=np.float64)
    s = np.asarray(shifts, dtype=np.float64)
    if not np.all(np.diff(k) > 0):
        raise InfeasibleEditError(f"Non-monotone displacement knots: {knots}")
    u = np.clip((t_ms[:, None] - k[None, :-1]) / np.diff(k)[None, :], 0.0, 1.0)
    h = 3.0 * u**2 - 2.0 * u**3
    return s[0] + (np.diff(s)[None, :] * h).sum(axis=1)


def _min_mapping_speed(knots: list[float], shifts: list[float]) -> float:
    ratios = np.diff(np.asarray(shifts, dtype=np.float64)) / np.diff(np.asarray(knots, dtype=np.float64))
    return float(min(1.0, (1.0 + 1.5 * ratios).min()))


def edit_halfwidth_local(
    beat_1d: np.ndarray,
    f: dict[str, float],
    m: dict[str, float],
    w: float,
    side: str = "up",
    t_ms: np.ndarray = T_MS,
) -> np.ndarray:
    """Local cubic-easing (3u^2 - 2u^3) editor modifying ONLY the target T-wave half-branch.

    Outside [Ton, Tpk] (for `side='up'`), displacement is identically 0 so all voltages outside
    the T-wave upslope are preserved bit-for-bit at original samples.
    """
    ton, toff, tpk, h1, h2 = f["Ton"], f["Toff"], m["tpk"], m["h1"], m["h2"]
    if h1 - ton < 4.0 or toff - h2 < 4.0:
        raise InfeasibleEditError("Half-maximum point too close to T onset or T offset.")
    if t_segment_min_ratio(f, m, w, side=side) < 0.3:
        raise InfeasibleEditError("Subsegment compressed below 0.3x original length.")
    if side == "up":
        n1 = tpk - (tpk - h1) * w
        knots, shifts = [ton, n1, tpk], [0.0, h1 - n1, 0.0]
    elif side == "down":
        n2 = tpk + (h2 - tpk) * w
        knots, shifts = [tpk, n2, toff], [0.0, h2 - n2, 0.0]
    else:
        raise ValueError(f"Local editor supports side='up' or 'down', got '{side}'.")
    if _min_mapping_speed(knots, shifts) < 0.3:
        raise InfeasibleEditError("Local mapping speed dropped below 0.3.")
    tau = np.clip(t_ms + _smoothstep_displacement(t_ms, knots, shifts), t_ms[0], t_ms[-1])
    return CubicSpline(t_ms, np.asarray(beat_1d, dtype=np.float64))(tau)


def match_local_halfwidth(
    beat_1d: np.ndarray,
    f: dict[str, float],
    m: dict[str, float],
    target_delta_ms: float,
    side: str = "up",
    t_ms: np.ndarray = T_MS,
) -> tuple[np.ndarray, float, float]:
    """Find local-editor parameter `w` whose measured half-width shift matches `target_delta_ms`
    within max(1 ms, 10% of |target|) via bracketed grid search + secant refinement.
    """
    base_val = (m["tpk"] - m["h1"]) if side == "up" else (m["h2"] - m["tpk"])
    target_val = base_val + target_delta_ms
    tol = max(1.0, 0.1 * abs(target_delta_ms))
    grid = np.round(np.arange(0.5, 1.5001, 0.05), 4)

    def _make(w_val: float) -> np.ndarray:
        return edit_halfwidth_local(beat_1d, f, m, float(w_val), side=side, t_ms=t_ms)

    def _measure(y_ed: np.ndarray) -> float:
        me = measure_t_line(y_ed, f, sign=m["sign"])
        return float(me["tpk"] - me["h1"]) if side == "up" else float(me["h2"] - me["tpk"])

    pts: list[tuple[float, float, np.ndarray]] = []
    for w_val in grid:
        try:
            y_ed = _make(float(w_val))
        except InfeasibleEditError:
            continue
        val = _measure(y_ed)
        if np.isfinite(val):
            pts.append((float(w_val), val, y_ed))
            if abs(val - target_val) <= tol:
                return y_ed, float(w_val), val - base_val

    if len(pts) < 2:
        raise InfeasibleEditError("Insufficient feasible local-editor grid points for dose matching.")

    # Find bracketing pair
    best_pair = None
    for (x0, v0, _), (x1, v1, _) in zip(pts[:-1], pts[1:]):
        if (v0 - target_val) * (v1 - target_val) <= 0 and v1 != v0:
            best_pair = (x0, x1, v0, v1)
            break
    if best_pair is None:
        raise InfeasibleEditError("Target half-width shift lies outside local-editor feasible range.")

    x0, x1, v0, v1 = best_pair
    x = x0 + (target_val - v0) * (x1 - x0) / (v1 - v0)
    for _ in range(3):
        y_ed = _make(x)
        v = _measure(y_ed)
        if not np.isfinite(v):
            raise InfeasibleEditError("Measurement failed during secant refinement.")
        if abs(v - target_val) <= tol:
            return y_ed, float(x), v - base_val
        if (v0 - target_val) * (v - target_val) <= 0:
            x1, v1 = x, v
        else:
            x0, v0 = x, v
        if v1 == v0:
            break
        x = x0 + (target_val - v0) * (x1 - x0) / (v1 - v0)

    raise InfeasibleEditError("Local-editor secant matching did not converge within tolerance.")


# ------------------------------------------------------------------ 2. Median-beat uniform JT / interval edits
def perturb_median_beat(beat_1d: np.ndarray, f: dict[str, float], params: dict[str, float]) -> np.ndarray:
    """Apply controlled amplitude and interval perturbations (including uniform JT via `QT` key)."""
    t = T_MS
    y = np.asarray(beat_1d, dtype=np.float64).copy()

    def _chord(a: float, e: float) -> np.ndarray:
        va, ve = float(np.interp(a, t, beat_1d)), float(np.interp(e, t, beat_1d))
        return va + (ve - va) * (t - a) / (e - a)

    for pname, (a, e) in [("P_amp", (f["Pon"], f["Poff"])), ("T_amp", (f["Ton"], f["Toff"]))]:
        s = float(params.get(pname, 1.0))
        if s != 1.0:
            y += (s - 1.0) * smooth_window_mask(t, a, e) * (beat_1d - _chord(a, e))

    sr, ss = float(params.get("R_amp", 1.0)), float(params.get("S_amp", 1.0))
    if sr != 1.0 or ss != 1.0:
        dev = beat_1d - _chord(f["Qon"], f["Qoff"])
        m_qrs = smooth_window_mask(t, f["Qon"], f["Qoff"], ramp_ms=4.0)
        y += m_qrs * ((sr - 1.0) * np.maximum(dev, 0.0) + (ss - 1.0) * np.minimum(dev, 0.0))

    dq = float(params.get("QRS_dur", 0.0))
    dpr = float(params.get("PR_seg", 0.0))
    dp = float(params.get("P_dur", 0.0))
    dqt = float(params.get("QT", 0.0))
    if dq == 0.0 and dpr == 0.0 and dp == 0.0 and dqt == 0.0:
        return y.astype(np.float32)

    fq = 1.0 + dq / (f["Qoff"] - f["Qon"])
    qon, qoff = f["Qon"] * fq, f["Qoff"] * fq
    shift = qon - f["Qon"]
    poff = f["Poff"] + shift - dpr
    pon = f["Pon"] + shift - dpr - dp
    g = 1.0 + dqt / (f["Toff"] - f["Qoff"])
    ton = qoff + (f["Ton"] - f["Qoff"]) * g
    toff = qoff + (f["Toff"] - f["Qoff"]) * g
    old = [float(t[0]), f["Pon"], f["Poff"], f["Qon"], 0.0, f["Qoff"], f["Ton"], f["Toff"], float(t[-1])]
    new = [float(t[0]), pon, poff, qon, 0.0, qoff, ton, toff, float(t[-1])]
    _check_monotone(new)
    return CubicSpline(t, y)(np.interp(t, new, old)).astype(np.float32)


# ------------------------------------------------------------------ 3. Exploratory 3-segment JT editor
def edit_three_segment_jt(
    beat_1d: np.ndarray,
    f: dict[str, float],
    h1: float,
    tpk: float,
    d1: float,
    d2: float,
    d3: float,
    tail_mode: str = "compress",
    t_ms: np.ndarray = T_MS,
) -> np.ndarray:
    """Scale J->h1 (S1), h1->Tpk (S2), and Tpk->Toff (S3) by (d1, d2, d3) ms.

    `tail_mode='compress'` absorbs the net shift in the post-Toff tail (primary);
    `tail_mode='shift'` rigidly translates the post-Toff tail without compression.
    """
    dt = d1 + d2 + d3
    old = [float(t_ms[0]), f["Pon"], f["Poff"], f["Qon"], 0.0, f["Qoff"], h1, tpk, f["Toff"]]
    new = [float(t_ms[0]), f["Pon"], f["Poff"], f["Qon"], 0.0, f["Qoff"], h1 + d1, tpk + d1 + d2, f["Toff"] + dt]
    if tail_mode == "compress":
        old.append(float(t_ms[-1]))
        new.append(float(t_ms[-1]))
    elif tail_mode != "shift":
        raise ValueError(f"Unsupported tail_mode '{tail_mode}'; expected 'compress' or 'shift'.")
    _check_monotone(old)
    _check_monotone(new)
    src = np.interp(t_ms, new, old)
    if tail_mode == "shift":
        after = t_ms > new[-1]
        src[after] = np.minimum(t_ms[after] - dt, t_ms[-1])
    return CubicSpline(t_ms, np.asarray(beat_1d, dtype=np.float64))(src)


# ------------------------------------------------------------------ 4. Raw 10-second 500 Hz 12-lead editors (Lima)
def edit_raw10s_halfwidth(
    sig_12x5000: np.ndarray,
    anchors_ms: list[float] | np.ndarray,
    f: dict[str, float],
    m: dict[str, float],
    w: float,
    fs: float = 500.0,
) -> tuple[np.ndarray, int]:
    """Apply synchronous 12-lead upslope half-width editing beat-by-beat on a raw 10-second ECG.

    Preserves RR intervals, P-QRS complexes, and Einthoven's law across all complete interior beats.
    """
    tt = np.arange(sig_12x5000.shape[1], dtype=np.float64) * (1000.0 / fs)
    ton, toff, tpk, h1, h2 = f["Ton"], f["Toff"], m["tpk"], m["h1"], m["h2"]
    n1 = tpk - (tpk - h1) * w
    old = [ton, h1, tpk, h2, toff]
    new = [ton, n1, tpk, h2, toff]
    _check_monotone(old)
    _check_monotone(new)
    inv = PchipInterpolator(new, old)
    cs_all = CubicSpline(tt, np.asarray(sig_12x5000, dtype=np.float64), axis=1)

    out = np.asarray(sig_12x5000, dtype=np.float64).copy()
    n_edited = 0
    for r_ms in anchors_ms:
        lo, hi = float(r_ms) + ton, float(r_ms) + toff
        if lo < tt[0] or hi > tt[-1]:
            continue
        mask = (tt >= lo) & (tt <= hi)
        rel = tt[mask] - float(r_ms)
        out[:, mask] = cs_all(float(r_ms) + inv(rel))
        n_edited += 1
    return out, n_edited


def plan_raw10s_jt_beats(
    anchors_ms: list[float] | np.ndarray,
    f: dict[str, float],
    t_start: float = 0.0,
    t_end: float = 9998.0,
) -> tuple[list[tuple[float, float]], int]:
    """Compute per-beat `[R + Qoff, next_Pon]` intervals for raw 10-s uniform JT stretching."""
    anc = np.asarray(anchors_ms, dtype=np.float64)
    rr_med = float(np.median(np.diff(anc))) if len(anc) > 1 else float("nan")
    plan: list[tuple[float, float]] = []
    n_boundary = 0
    for j, r_ms in enumerate(anc):
        x_end = anc[j + 1] + f["Pon"] if j + 1 < len(anc) else r_ms + rr_med + f["Pon"]
        if r_ms + f["Qoff"] < t_start or not np.isfinite(x_end) or x_end > t_end:
            n_boundary += 1
            continue
        plan.append((float(r_ms), float(x_end)))
    return plan, n_boundary


def is_raw10s_jt_feasible(
    plan: list[tuple[float, float]],
    f: dict[str, float],
    delta_jt_ms: float,
    tp_min_ms: float = 20.0,
) -> bool:
    """Verify every interior beat retains TP gap >= 20 ms after uniform JT shift `delta_jt_ms`."""
    if delta_jt_ms == 0.0:
        return True
    if not plan:
        return False
    tp_gaps = np.array([x_end - (r_ms + f["Toff"]) for r_ms, x_end in plan], dtype=np.float64)
    return bool((tp_gaps - max(delta_jt_ms, 0.0) >= tp_min_ms).all())


def edit_raw10s_jt(
    sig_12xN: np.ndarray,
    plan: list[tuple[float, float]],
    f: dict[str, float],
    delta_jt_ms: float,
    fs: float = 500.0,
) -> np.ndarray:
    """Apply synchronous 12-lead uniform full-JT stretching across interior beats on raw 10-s ECG."""
    out = np.asarray(sig_12xN, dtype=np.float64).copy()
    if delta_jt_ms == 0.0:
        return out
    tt = np.arange(out.shape[1], dtype=np.float64) * (1000.0 / fs)
    cs_all = CubicSpline(tt, out, axis=1)
    g = 1.0 + delta_jt_ms / (f["Toff"] - f["Qoff"])
    for r_ms, x_end in plan:
        qoff = r_ms + f["Qoff"]
        old = [qoff, r_ms + f["Ton"], r_ms + f["Toff"], x_end]
        new = [qoff, qoff + (f["Ton"] - f["Qoff"]) * g, qoff + (f["Toff"] - f["Qoff"]) * g, x_end]
        _check_monotone(old)
        _check_monotone(new)
        mask = (tt >= qoff) & (tt <= x_end)
        out[:, mask] = cs_all(np.interp(tt[mask], new, old))
    return out


# ------------------------------------------------------------------ 5. Drug-trial 1000 Hz baseline synthetic editors
def edit_raw10s_tamp(
    sig_12xN: np.ndarray,
    anchors_ms: list[float] | np.ndarray,
    f: dict[str, float],
    scale: float,
    fs: float = 1000.0,
    ramp_ms: float = 8.0,
) -> np.ndarray:
    """Scale T-wave amplitude across `[Qoff, Toff]` synchronously on all 12 leads."""
    out = np.asarray(sig_12xN, dtype=np.float64).copy()
    if scale == 1.0:
        return out
    tt = np.arange(out.shape[1], dtype=np.float64) * (1000.0 / fs)
    for r_ms in anchors_ms:
        a, e = float(r_ms) + f["Qoff"], float(r_ms) + f["Toff"]
        if a < tt[0] or e > tt[-1]:
            continue
        mask = (tt >= a) & (tt <= e)
        t_seg = tt[mask]
        ia = int(np.clip(np.searchsorted(tt, a) - 1, 0, len(tt) - 2))
        ie = int(np.clip(np.searchsorted(tt, e) - 1, 0, len(tt) - 2))
        wa = (a - tt[ia]) / (tt[ia + 1] - tt[ia])
        we = (e - tt[ie]) / (tt[ie + 1] - tt[ie])
        va = out[:, ia] * (1.0 - wa) + out[:, ia + 1] * wa
        ve = out[:, ie] * (1.0 - we) + out[:, ie + 1] * we
        chord = va[:, None] + (ve - va)[:, None] * (t_seg - a) / (e - a)
        w_mask = smooth_window_mask(t_seg, a, e, ramp_ms=ramp_ms)
        out[:, mask] = out[:, mask] + (scale - 1.0) * w_mask * (out[:, mask] - chord)
    return out


def edit_raw10s_pr(
    sig_12xN: np.ndarray,
    anchors_ms: list[float] | np.ndarray,
    f: dict[str, float],
    delta_pr_ms: float,
    fs: float = 1000.0,
    tp_min_ms: float = 20.0,
    pr_seg_min_ms: float = 8.0,
) -> np.ndarray:
    """Shift PR interval by `delta_pr_ms` synchronously across all 12 leads on raw 10-s ECG."""
    out = np.asarray(sig_12xN, dtype=np.float64).copy()
    if delta_pr_ms == 0.0:
        return out
    tt = np.arange(out.shape[1], dtype=np.float64) * (1000.0 / fs)
    anc = np.asarray(anchors_ms, dtype=np.float64)
    rr_med = float(np.median(np.diff(anc)))
    plan = []
    for j, r_ms in enumerate(anc):
        b_start = anc[j - 1] + f["Toff"] if j >= 1 else r_ms - rr_med + f["Toff"]
        if b_start < tt[0] or r_ms + f["Qon"] > tt[-1]:
            continue
        plan.append((float(r_ms), float(b_start)))
    if not plan:
        raise InfeasibleEditError("No feasible interior beats for PR editing.")
    tp_gaps = np.array([r_ms + f["Pon"] - b_start for r_ms, b_start in plan])
    if not (tp_gaps - max(delta_pr_ms, 0.0) >= tp_min_ms).all():
        raise InfeasibleEditError("PR edit violates minimum TP gap.")
    if delta_pr_ms < 0 and (f["Qon"] - f["Poff"] - abs(delta_pr_ms) < pr_seg_min_ms):
        raise InfeasibleEditError("PR shortening violates minimum PR-segment duration.")

    cs_all = CubicSpline(tt, out, axis=1)
    for r_ms, b_start in plan:
        old = [b_start, r_ms + f["Pon"], r_ms + f["Poff"], r_ms + f["Qon"]]
        new = [b_start, r_ms + f["Pon"] - delta_pr_ms, r_ms + f["Poff"] - delta_pr_ms, r_ms + f["Qon"]]
        _check_monotone(old)
        _check_monotone(new)
        mask = (tt >= b_start) & (tt <= old[-1])
        out[:, mask] = cs_all(np.interp(tt[mask], new, old))
    return out


def edit_raw10s_rr(
    sig_12xN: np.ndarray,
    anchors_ms: list[float] | np.ndarray,
    f: dict[str, float],
    delta_rr_ms: float,
    fs: float = 1000.0,
    tp_min_ms: float = 20.0,
) -> np.ndarray:
    """Shift RR interval by `delta_rr_ms` solely via TP-segment scaling with periodic tail extension."""
    out_in = np.asarray(sig_12xN, dtype=np.float64)
    if delta_rr_ms == 0.0:
        return out_in.copy()
    tt = np.arange(out_in.shape[1], dtype=np.float64) * (1000.0 / fs)
    anc = np.asarray(anchors_ms, dtype=np.float64)
    toff, pon = f["Toff"], f["Pon"]
    tp_gaps = (anc[1:] + pon) - (anc[:-1] + toff)
    if not (len(tp_gaps) and (tp_gaps >= tp_min_ms).all() and (tp_gaps + min(delta_rr_ms, 0.0) >= tp_min_ms).all()):
        raise InfeasibleEditError("RR edit violates minimum TP gap.")

    if delta_rr_ms < 0:
        comp = anc[anc + toff <= tt[-1]]
        a0, al = int(round((comp[0] + toff) * fs / 1000.0)), int(round((comp[-1] + toff) * fs / 1000.0))
        seg_len_ms = (al - a0) * 1000.0 / fs
        delta_v = out_in[:, al : al + 1] - out_in[:, a0 : a0 + 1]
        pieces, ext_anc, k = [out_in[:, : al + 1]], list(comp), 0
        while True:
            k += 1
            pieces.append(out_in[:, a0 + 1 : al + 1] + k * delta_v)
            ext_anc += list(comp[1:] + k * seg_len_ms)
            if al * (1000.0 / fs) + k * seg_len_ms + (len(ext_anc) - 1) * delta_rr_ms >= tt[-1] + 2.0:
                break
            if k > 10:
                raise InfeasibleEditError("RR periodic tail extension exceeded limit.")
        ext = np.concatenate(pieces, axis=1)
        anc_use = np.asarray(ext_anc, dtype=np.float64)
    else:
        ext = out_in
        anc_use = anc

    old, new, shift_acc = [0.0], [0.0], 0.0
    for j in range(len(anc_use) - 1):
        aj, bj = anc_use[j] + toff, anc_use[j + 1] + pon
        old += [aj, bj]
        new += [aj + shift_acc, bj + shift_acc + delta_rr_ms]
        shift_acc += delta_rr_ms
    end_ms = (ext.shape[1] - 1) * (1000.0 / fs)
    old.append(end_ms)
    new.append(end_ms + shift_acc)
    _check_monotone(old)
    _check_monotone(new)

    t_old = np.interp(tt, new, old)
    t_ext = np.arange(ext.shape[1], dtype=np.float64) * (1000.0 / fs)
    out = CubicSpline(t_ext, ext, axis=1)(t_old)
    return out
