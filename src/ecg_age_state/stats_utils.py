"""Statistical utilities matching all manuscript and supplemental analyses.

Includes:
  - Through-the-origin per-unit dose-response slopes (years per 10 ms)
  - Two-sided one-sample Student-t tests and 95% confidence intervals
  - Holm-Bonferroni sequentially rejective multiple testing adjustment
  - Participant-blocked percentile bootstrap CIs (default 2,000 resamples, seed 42)
  - Within-participant demeaned OLS regression with participant-clustered bootstrap
  - Two one-sided tests (TOST) equivalence check for 24-hour washout recovery
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def origin_slope_per_10ms(dx_ms: np.ndarray, dy_years: np.ndarray) -> np.ndarray:
    """Compute through-the-origin slope `10 * sum(dx * dy) / sum(dx^2)` along the last axis."""
    dx = np.asarray(dx_ms, dtype=np.float64)
    dy = np.asarray(dy_years, dtype=np.float64)
    num = np.sum(dx * dy, axis=-1)
    den = np.sum(dx * dx, axis=-1)
    return 10.0 * num / den


def student_t_summary(values: np.ndarray, alpha: float = 0.05) -> dict[str, float | int]:
    """Mean, SD, two-sided Student-t CI, two-sided P value, and positive fraction."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return {"n": int(n), "mean": float(v.mean()) if n else float("nan")}
    mean = float(v.mean())
    sd = float(v.std(ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    res = stats.ttest_1samp(v, 0.0)
    return {
        "n": int(n),
        "mean": mean,
        "sd": sd,
        "ci_lo": mean - t_crit * se,
        "ci_hi": mean + t_crit * se,
        "t_stat": float(res.statistic),
        "p_t": float(res.pvalue),
        "frac_positive": float(np.mean(v > 0.0)),
    }


def holm_adjust(p_values: list[float] | np.ndarray) -> list[float]:
    """Holm (1979) step-down sequentially rejective P-value adjustment."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int | None]:
    """Participant-level percentile bootstrap CI alongside two-sided one-sample t-test P."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 3:
        return {
            "n": int(n),
            "mean": float(v.mean()) if n else None,
            "sd": None,
            "lo": None,
            "hi": None,
            "p_t": None,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    draws = v[idx].mean(axis=1)
    q_lo, q_hi = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    return {
        "n": int(n),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)),
        "lo": float(np.percentile(draws, q_lo)),
        "hi": float(np.percentile(draws, q_hi)),
        "p_t": float(stats.ttest_1samp(v, 0.0).pvalue),
        "frac_positive": float(np.mean(v > 0.0)),
    }


def tost_equivalence(values: np.ndarray, margin: float = 1.0) -> dict[str, float | int | bool]:
    """Two one-sided t tests (TOST) for equivalence within [-margin, +margin] (90% CI)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    mean = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(n))
    t_lo = (mean + margin) / se
    t_hi = (margin - mean) / se
    p_lo = float(stats.t.sf(t_lo, df=n - 1))
    p_hi = float(stats.t.sf(t_hi, df=n - 1))
    t90 = float(stats.t.ppf(0.95, df=n - 1))
    return {
        "n": int(n),
        "mean": mean,
        "ci90_lo": mean - t90 * se,
        "ci90_hi": mean + t90 * se,
        "p_tost": max(p_lo, p_hi),
        "equivalent": bool(max(p_lo, p_hi) < 0.05),
    }


def within_subject_regression(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, object]:
    """Fixed-effects within-participant demeaned OLS with participant-clustered bootstrap CIs."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g = np.asarray(groups)

    Xd = X - pd.DataFrame(X).groupby(g).transform("mean").to_numpy()
    yd = y - pd.Series(y).groupby(g).transform("mean").to_numpy()
    coef = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    resid = yd - Xd @ coef
    within_r2 = float(1.0 - np.sum(resid**2) / np.sum(yd**2))

    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    boot_coefs = []
    for _ in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        xs, ys = [], []
        for cid in chosen:
            m = g == cid
            xs.append(Xd[m])
            ys.append(yd[m])
        xb = np.vstack(xs)
        yb = np.concatenate(ys)
        boot_coefs.append(np.linalg.lstsq(xb, yb, rcond=None)[0])
    boot_arr = np.asarray(boot_coefs)
    return {
        "n_obs": int(len(y)),
        "n_participants": int(len(uniq)),
        "coef": [float(c) for c in coef],
        "ci95_lo": [float(v) for v in np.percentile(boot_arr, 2.5, axis=0)],
        "ci95_hi": [float(v) for v in np.percentile(boot_arr, 97.5, axis=0)],
        "within_r2": within_r2,
    }
