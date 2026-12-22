"""ECG fiducial delineation and T-wave upslope half-width measurement.

Includes:
  1. GE Marquette 12SL fiducial coordinate conversion (PTB-XL+).
  2. Calibrated 8-independent-lead automated delineator (calibrated against 12SL on
     3,000 PTB-XL development ECGs for Chapman external validation and paired bridge).
  3. Line-baseline T-wave measurement (`measure_t_line`: peak, peak time, upslope
     half-width `tpk - h1`, downslope half-width `h2 - tpk`, FWHM, area, slopes).
  4. Single-lead in-vivo T-wave measurement (`measure_single_lead_t`) for drug/exercise cohorts.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .beat_extraction import T_MS, beat_limits

INDEPENDENT_8_LEADS = [0, 1, 6, 7, 8, 9, 10, 11]  # I, II, V1-V6
FIDUCIAL_KEYS = ["Pon", "Poff", "Qon", "Qoff", "Ton", "Toff"]
MIN_T_PEAK_MV = 0.05
MIN_T_SIDE_MS = 20.0

# Exact parameters calibrated against commercial GE 12SL on 3,000 PTB-XL development ECGs
CALIBRATED_DETECTOR_PARAMS = {
    "a_on": 0.03,
    "a_off": 0.05,
    "t_on": 0.9,
    "t_off": 0.4,
    "p_on": 0.4,
    "p_off": 0.3,
    "p_min": 0.015,
    "bias": {
        "Pon": 14.0,
        "Poff": -12.0,
        "Qon": -6.0,
        "Qoff": 0.0,
        "Ton": 0.0,
        "Toff": -48.0,
    },
    "ton_lin": [
        -14.249671987247556,
        0.7241980885339622,
        0.4680458768586402,
        -0.2787465620287547,
        0.264171726787049,
    ],
    "R_amp_offset": 0.0507354736328125,
}


def fiducials_from_12sl(row) -> dict[str, float]:
    """Convert PTB-XL+ 12SL global fiducial columns to ms relative to the lead II R peak."""
    r_ms = float(row["QRS_On_Global"]) + float(row["R_PeakTime_II"])
    mapping = [
        ("Pon", "P_On_Global"),
        ("Poff", "P_Off_Global"),
        ("Qon", "QRS_On_Global"),
        ("Qoff", "QRS_Off_Global"),
        ("Ton", "T_On_Global"),
        ("Toff", "T_Off_Global"),
    ]
    return {k: float(row[col]) - r_ms for k, col in mapping}


def _smooth(v: np.ndarray, k: int = 3) -> np.ndarray:
    return np.convolve(v, np.ones(k) / k, mode="same")


def _walk_below(curve: np.ndarray, start: int, step: int, thr: float, lo_i: int, hi_i: int, run: int = 2) -> int | None:
    i, cnt = start, 0
    while lo_i <= i <= hi_i:
        cnt = cnt + 1 if curve[i] < thr else 0
        if cnt >= run:
            return i - step * (run - 1)
        i += step
    return None


def delineate_median_beat(
    beat_12x250: np.ndarray,
    rr_ms: float,
    params: dict | None = None,
    raw: bool = False,
) -> dict[str, float]:
    """Delineate global P/QRS/T fiducials (ms relative to R peak) on a 12×250 median beat."""
    prm = params or CALIBRATED_DETECTOR_PARAMS
    out: dict[str, float] = {k: float("nan") for k in FIDUCIAL_KEYS}
    out.update(R_amp_II=float("nan"), p_peak=float("nan"), Tpk_dev=float("nan"))

    lo, hi = beat_limits(rr_ms)
    ilo = int(np.searchsorted(T_MS, lo))
    ihi = int(np.searchsorted(T_MS, hi, side="right") - 1)

    x = np.asarray(beat_12x250, dtype=np.float64)[INDEPENDENT_8_LEADS]
    sv = _smooth(np.abs(np.gradient(x, 4.0, axis=1)).sum(axis=0))

    i0 = 100  # R peak at 0 ms
    win = np.arange(i0 - 20, i0 + 21)
    qpk = int(win[np.argmax(sv[win])])
    floor = float(np.percentile(sv[ilo : ihi + 1], 10))
    amp = sv[qpk] - floor

    on = _walk_below(sv, qpk, -1, floor + prm["a_on"] * amp, max(ilo, i0 - 50), qpk)
    off = _walk_below(sv, qpk, 1, floor + prm["a_off"] * amp, qpk, min(ihi, i0 + 60))
    if on is None or off is None:
        return out

    qon, qoff = float(T_MS[on]), float(T_MS[off])
    a_iso = int(np.searchsorted(T_MS, qon - 20.0))
    e_iso = int(np.searchsorted(T_MS, qon - 8.0))
    iso = x[:, a_iso : e_iso + 1].mean(axis=1, keepdims=True)
    dev = np.sqrt(((x - iso) ** 2).mean(axis=0))

    # T wave
    ta = int(np.searchsorted(T_MS, qoff + 60.0))
    te = min(ihi, int(np.searchsorted(T_MS, qon + 560.0)))
    if te - ta < 10:
        return out
    tpk = ta + int(np.argmax(dev[ta : te + 1]))
    tfl = float(np.min(dev[tpk : ihi + 1]))
    tamp = dev[tpk] - tfl
    toff = _walk_below(dev, tpk, 1, tfl + prm["t_off"] * tamp, tpk, ihi)
    ton = _walk_below(dev, tpk, -1, tfl + prm["t_on"] * tamp, off + 2, tpk)
    out["Tpk_dev"] = float(T_MS[tpk])

    # P wave
    pa = max(ilo, int(np.searchsorted(T_MS, qon - 300.0)))
    pe = int(np.searchsorted(T_MS, qon - 40.0))
    ppk = None
    if pe - pa >= 5:
        ppk = pa + int(np.argmax(dev[pa : pe + 1]))
        out["p_peak"] = float(dev[ppk])
    pon = poff = None
    if ppk is not None and dev[ppk] >= prm["p_min"]:
        f1 = float(dev[ilo : ppk + 1].min())
        f2 = float(dev[ppk : on + 1].min())
        pon = _walk_below(dev, ppk, -1, f1 + prm["p_on"] * (dev[ppk] - f1), ilo, ppk)
        poff = _walk_below(dev, ppk, 1, f2 + prm["p_off"] * (dev[ppk] - f2), ppk, on)

    bias = {k: 0.0 for k in FIDUCIAL_KEYS} if raw else prm["bias"]
    for k, idx in (("Pon", pon), ("Poff", poff), ("Qon", on), ("Qoff", off), ("Ton", ton), ("Toff", toff)):
        if idx is not None:
            out[k] = float(T_MS[idx]) - float(bias[k])

    if not raw and "ton_lin" in prm and np.isfinite(out["Ton"]) and np.isfinite(out["Toff"]):
        c = prm["ton_lin"]
        v = c[0] + c[1] * qoff + c[2] * T_MS[tpk] + c[3] * (out["Ton"] + bias["Ton"]) + c[4] * (out["Toff"] + bias["Toff"])
        v = 4.0 * np.round(v / 4.0)
        out["Ton"] = float(np.clip(v, qoff + 4.0, T_MS[tpk] - 4.0))

    ii_idx = np.where((T_MS >= qon) & (T_MS <= qoff))[0]
    xb = np.asarray(beat_12x250, dtype=np.float64)[1]
    iso_ii = float(xb[a_iso : e_iso + 1].mean())
    out["R_amp_II"] = float(xb[ii_idx].max() - iso_ii) if len(ii_idx) else float("nan")
    return out


def fiducials_eligible(f: dict[str, float], rr_ms: float, r_amp_ii: float) -> bool:
    """Check geometric eligibility criteria for synthetic waveform editing (Supplemental Methods)."""
    lo, hi = beat_limits(rr_ms)
    seq = [f["Pon"], f["Poff"], f["Qon"], 0.0, f["Qoff"], f["Ton"], f["Toff"]]
    return (
        np.isfinite(r_amp_ii)
        and r_amp_ii >= 0.3
        and all(np.isfinite(seq))
        and all(a < b for a, b in zip(seq[:-1], seq[1:]))
        and f["Pon"] >= max(-330.0, lo + 20.0)
        and f["Toff"] <= min(530.0, hi - 20.0)
        and (f["Qon"] - f["Poff"]) >= 38.0
    )


def measure_t_line(beat_1d: np.ndarray, f: dict[str, float], sign: float | None = None) -> dict[str, float]:
    """Measure T-wave amplitude, peak time, rising/falling half-maximum times (h1, h2),
    area, and peak slopes relative to the linear baseline connecting T onset to T offset.
    """
    ton, toff = float(f["Ton"]), float(f["Toff"])
    tt = np.arange(np.ceil(ton), np.floor(toff) + 1e-9, 1.0)
    cs = CubicSpline(T_MS, np.asarray(beat_1d, dtype=np.float64))
    va, ve = float(cs(ton)), float(cs(toff))
    dev = cs(tt) - (va + (ve - va) * (tt - ton) / (toff - ton))
    if sign is None:
        sign = 1.0 if dev.max() >= -dev.min() else -1.0
    v = sign * dev
    ip = int(np.argmax(v))
    pk = float(v[ip])
    out = {
        "peak": pk,
        "tpk": float(tt[ip]),
        "sign": float(sign),
        "area": float(np.trapezoid(v, tt)),
        "h1": float("nan"),
        "h2": float("nan"),
        "up": float("nan"),
        "down": float("nan"),
        "upslope_halfwidth_ms": float("nan"),
    }
    if pk <= 0.0:
        return out
    half = 0.5 * pk
    lo = np.where(v[:ip] <= half)[0]
    hi = np.where(v[ip:] <= half)[0]
    if len(lo):
        i = int(lo[-1])
        out["h1"] = float(tt[i] + (half - v[i]) / (v[i + 1] - v[i]))
        out["upslope_halfwidth_ms"] = float(out["tpk"] - out["h1"])
    if len(hi):
        i = ip + int(hi[0])
        out["h2"] = float(tt[i - 1] + (v[i - 1] - half) / (v[i - 1] - v[i]))
    dv = np.gradient(v, 1.0)
    if ip >= 2:
        out["up"] = float(dv[:ip].max())
    if len(v) - ip >= 2:
        out["down"] = float(-dv[ip:].min())
    return out


def is_t_wave_eligible(m: dict[str, float], f: dict[str, float]) -> bool:
    """Require upright T wave with amplitude >= 0.05 mV, >= 20 ms each side, and finite h1/h2."""
    return bool(
        m["sign"] > 0
        and m["peak"] >= MIN_T_PEAK_MV
        and (m["tpk"] - f["Ton"]) >= MIN_T_SIDE_MS
        and (f["Toff"] - m["tpk"]) >= MIN_T_SIDE_MS
        and np.isfinite(m["h1"])
        and np.isfinite(m["h2"])
    )


def measure_single_lead_t(beat_1d: np.ndarray, qrs_ms: float, jt_ms: float) -> dict[str, float]:
    """Measure T-wave morphology on a single-lead 250 Hz median beat (for in-vivo cohorts)."""
    out = {k: float("nan") for k in ("t_amp", "tpk_ms", "s2_ms", "fwhm_ms", "t_foot_tan", "st_flat_tan", "t_foot_10")}
    if not (np.isfinite(qrs_ms) and np.isfinite(jt_ms) and 40.0 <= qrs_ms <= 200.0 and 120.0 <= jt_ms <= 600.0):
        return out
    cs = CubicSpline(T_MS, np.asarray(beat_1d, dtype=np.float64))
    base = float(np.median(cs(np.arange(-110.0, -55.0, 2.0))))
    qoff = 0.55 * qrs_ms
    toff = min(qoff + jt_ms + 30.0, float(T_MS[-1]) - 8.0)
    tt = np.arange(qoff + 20.0, toff, 1.0)
    if len(tt) < 30:
        return out
    vv = cs(tt) - base
    ip = int(np.argmax(vv))
    peak, pk = float(vv[ip]), float(tt[ip])
    if peak < 0.05 or ip < 5 or ip >= len(tt) - 5:
        return out

    def _cross_last(ts: np.ndarray, vs: np.ndarray, level: float) -> float:
        hit = np.flatnonzero((vs[:-1] <= level) & (vs[1:] > level))
        if not len(hit):
            return float("nan")
        k = int(hit[-1])
        return float(ts[k] + (ts[k + 1] - ts[k]) * (level - vs[k]) / (vs[k + 1] - vs[k]))

    h1 = _cross_last(tt[: ip + 1], vv[: ip + 1], 0.5 * peak)
    h2 = _cross_last(tt[ip:][::-1], vv[ip:][::-1], 0.5 * peak)
    t10 = _cross_last(tt[: ip + 1], vv[: ip + 1], 0.1 * peak)
    dy = cs(tt[: ip + 1], 1)
    km = int(np.argmax(dy))
    ton_tan = float(tt[km] - vv[km] / dy[km]) if dy[km] > 0 else float("nan")
    if np.isfinite(ton_tan):
        ton_tan = float(np.clip(ton_tan, qoff + 4.0, h1 - 4.0)) if (np.isfinite(h1) and h1 > qoff + 8.0) else float("nan")

    out["t_amp"] = peak
    out["tpk_ms"] = pk
    if np.isfinite(h1):
        out["s2_ms"] = pk - h1
    if np.isfinite(h1) and np.isfinite(h2):
        out["fwhm_ms"] = h2 - h1
    if np.isfinite(h1) and np.isfinite(ton_tan):
        out["t_foot_tan"] = h1 - ton_tan
        out["st_flat_tan"] = ton_tan - qoff
    if np.isfinite(h1) and np.isfinite(t10) and t10 < h1:
        out["t_foot_10"] = h1 - t10
    return out
