"""Smooth paired segment swapping, exact 2^K Shapley attribution, isolated RR-window control,
and 3-factor T-wave counterfactual dissection (zero retraining).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline

from .beat_extraction import T_MS, isolate_beat

# Primary physiological segmentations (ms relative to R peak = 0 ms)
RAMP_MS = 12.0  # Raised-cosine half-width (24 ms = 6 samples total transition)

SEG6_NAMES = ["Left_tail", "P_PR", "QRS", "ST_earlyT", "T_wave", "Right_tail"]
SEG6_CUTS = [-220.0, -48.0, 52.0, 156.0, 428.0]

SEG3_NAMES = ["Atrial_PR[-400,-48]", "QRS_ST[-48,+156]", "T_and_Tail[+156,+596]"]
SEG3_CUTS = [-48.0, 156.0]


def build_partition_masks(t_ms: np.ndarray, cuts: list[float], ramp_ms: float = RAMP_MS) -> np.ndarray:
    """Construct K = len(cuts) + 1 raised-cosine masks summing identically to 1.0 everywhere."""
    steps = []
    for cut in cuts:
        u = np.clip((t_ms - cut) / ramp_ms, -1.0, 1.0)
        steps.append(0.5 * (1.0 + np.sin(0.5 * np.pi * u)))
    masks = [1.0 - steps[0]]
    for i in range(len(steps) - 1):
        masks.append(steps[i] - steps[i + 1])
    masks.append(steps[-1])
    weights = np.stack(masks, axis=0).astype(np.float32)
    if not np.allclose(weights.sum(axis=0), 1.0, atol=1e-6):
        raise RuntimeError("Raised-cosine partition masks failed partition-of-unity check.")
    return weights


def precompute_shapley_subsets(num_segments: int) -> tuple[np.ndarray, np.ndarray]:
    """Return all 2^K binary subset bitmaps `(2^K, K)` and exact Shapley weight matrix `(K, 2^K)`.

    For model evaluations `F` of shape `(N, 2^K)`, the exact Shapley values per pair are
    `phi = F @ C.T`, which satisfies the exact efficiency identity `phi.sum(axis=1) == F[:, -1] - F[:, 0]`.
    """
    n_sub = 1 << num_segments
    bits = np.zeros((n_sub, num_segments), dtype=np.float32)
    for mask in range(n_sub):
        for k in range(num_segments):
            if (mask >> k) & 1:
                bits[mask, k] = 1.0

    weights = np.zeros((num_segments, n_sub), dtype=np.float64)
    fact = [math.factorial(i) for i in range(num_segments + 1)]
    denom = float(fact[num_segments])
    for mask in range(n_sub):
        s_size = int(bits[mask].sum())
        for k in range(num_segments):
            if (mask >> k) & 1:
                w = fact[s_size - 1] * fact[num_segments - s_size] / denom
                weights[k, mask] += w
                weights[k, mask ^ (1 << k)] -= w
    return bits, weights


def compose_subset_waveforms(
    beats_a: np.ndarray,
    beats_b: np.ndarray,
    masks: np.ndarray,
    bits: np.ndarray,
) -> np.ndarray:
    """Blend paired beats `(N, L)` across all `2^K` segment subsets -> `(N * 2^K, 1, L)` float32."""
    a = np.asarray(beats_a, dtype=np.float32)
    b = np.asarray(beats_b, dtype=np.float32)
    diff = b - a
    subset_masks = bits @ masks  # (2^K, L)
    blended = a[:, None, :] + diff[:, None, :] * subset_masks[None, :, :]
    return blended.reshape(len(a) * len(bits), 1, a.shape[-1]).astype(np.float32)


def decompose_shapley_predictions(
    preds_flat: np.ndarray,
    n_pairs: int,
    shapley_weights: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact Shapley shares, total shifts, and forward/backward single-segment swaps."""
    k_seg, n_sub = shapley_weights.shape
    f_mat = np.asarray(preds_flat, dtype=np.float64).reshape(n_pairs, n_sub)
    total = f_mat[:, -1] - f_mat[:, 0]
    shapley = f_mat @ shapley_weights.T
    forward = np.column_stack([f_mat[:, 1 << k] - f_mat[:, 0] for k in range(k_seg)])
    backward = np.column_stack([f_mat[:, -1] - f_mat[:, (n_sub - 1) ^ (1 << k)] for k in range(k_seg)])
    return {
        "total": total,
        "shapley": shapley,
        "forward": forward,
        "backward": backward,
    }


def boundary_gradient_ratio(beat_a: np.ndarray, beat_b: np.ndarray, swapped: np.ndarray) -> float:
    """Check seam smoothness: max |diff(swapped)| divided by max(|diff(a)|, |diff(b)|)."""
    max_orig = max(float(np.max(np.abs(np.diff(beat_a)))), float(np.max(np.abs(np.diff(beat_b)))))
    if max_orig <= 0.0:
        return 1.0
    return float(np.max(np.abs(np.diff(swapped))) / max_orig)


def apply_rr_window_control(raw_median_a: np.ndarray, target_rr_ms: float) -> np.ndarray:
    """Keep reference waveform A fixed while applying only target state B's RR isolation window."""
    return isolate_beat(raw_median_a, target_rr_ms).astype(np.float32)


def twave_baseline_and_peak(
    beat_1d: np.ndarray,
    t_ms: np.ndarray = T_MS,
    t_lo: float = 156.0,
    t_hi: float = 428.0,
) -> tuple[np.ndarray, float, float]:
    """Linear baseline across [t_lo, t_hi] and upright T-wave peak location and amplitude."""
    i0 = int(np.argmin(np.abs(t_ms - t_lo)))
    i1 = int(np.argmin(np.abs(t_ms - t_hi)))
    v0 = float(np.median(beat_1d[max(0, i0 - 1) : i0 + 2]))
    v1 = float(np.median(beat_1d[max(0, i1 - 1) : min(len(beat_1d), i1 + 2)]))
    base = v0 + (v1 - v0) * np.clip((t_ms - t_ms[i0]) / (t_ms[i1] - t_ms[i0]), 0.0, 1.0)
    mask = (t_ms >= 160.0) & (t_ms <= 400.0)
    idx_m = np.where(mask)[0]
    rel = beat_1d[idx_m] - base[idx_m]
    ip = int(idx_m[int(np.argmax(rel))])
    return base, float(t_ms[ip]), float(beat_1d[ip] - base[ip])


def build_twave_counterfactuals(
    beats_a: np.ndarray,
    beats_b: np.ndarray,
    t_ms: np.ndarray = T_MS,
    w_t: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Build T-wave internal counterfactuals inside +156 to +428 ms (12 ms raised-cosine seams).

    Constructs:
      - `full_T`: intact T-wave segment swap (A -> B)
      - `amp_only`: pure amplitude scaling of A's T wave to match B's peak amplitude
      - `shift_only`: pure rigid temporal shift of A's T wave by Δt_peak = tpk_B - tpk_A
      - `amp_plus_shift`: rigid temporal shift + amplitude scaling of A's T wave
      - `shape_time_no_amp`: amplitude-matched swap (B's T wave rescaled to A's peak amplitude,
        retaining B's shape and peak timing while eliminating peak-amplitude difference)
    """
    if w_t is None:
        w6 = build_partition_masks(t_ms, SEG6_CUTS, RAMP_MS)
        w_t = w6[SEG6_NAMES.index("T_wave")]

    n = len(beats_a)
    full_t = np.empty_like(beats_a, dtype=np.float32)
    amp_only = np.empty_like(beats_a, dtype=np.float32)
    shift_only = np.empty_like(beats_a, dtype=np.float32)
    amp_plus_shift = np.empty_like(beats_a, dtype=np.float32)
    shape_time_no_amp = np.empty_like(beats_a, dtype=np.float32)
    d_tpks, amp_ratios = [], []

    for i in range(n):
        a = np.asarray(beats_a[i], dtype=np.float64)
        b = np.asarray(beats_b[i], dtype=np.float64)
        base_a, tpk_a, amp_a = twave_baseline_and_peak(a, t_ms)
        base_b, tpk_b, amp_b = twave_baseline_and_peak(b, t_ms)
        dt = float(np.clip(tpk_b - tpk_a, -80.0, 80.0))
        ratio = float(np.clip(amp_b / amp_a, 0.3, 2.5)) if (amp_a > 0.04 and amp_b > 0.04) else 1.0
        d_tpks.append(dt)
        amp_ratios.append(ratio)

        full_t[i] = (a + w_t * (b - a)).astype(np.float32)

        a_amp = base_a + (a - base_a) * ratio
        amp_only[i] = (a + w_t * (a_amp - a)).astype(np.float32)

        cs_a = CubicSpline(t_ms, a - base_a, extrapolate=True)
        t_src = np.clip(t_ms - dt, t_ms[0], t_ms[-1])
        a_sh = base_a + cs_a(t_src)
        shift_only[i] = (a + w_t * (a_sh - a)).astype(np.float32)

        a_sh_amp = base_a + cs_a(t_src) * ratio
        amp_plus_shift[i] = (a + w_t * (a_sh_amp - a)).astype(np.float32)

        b_norm = base_b + (b - base_b) / ratio
        shape_time_no_amp[i] = (a + w_t * (b_norm - a)).astype(np.float32)

    waveforms = {
        "full_T": full_t,
        "amp_only": amp_only,
        "shift_only": shift_only,
        "amp_plus_shift": amp_plus_shift,
        "shape_time_no_amp": shape_time_no_amp,
    }
    stats_out = {
        "mean_dtpk_ms": float(np.mean(d_tpks)) if d_tpks else float("nan"),
        "mean_amp_ratio": float(np.mean(amp_ratios)) if amp_ratios else float("nan"),
    }
    return waveforms, stats_out


def subject_averaged_mean_beat(beats: np.ndarray, subject_ids: np.ndarray) -> np.ndarray:
    """Average replicate beats within each participant first, then take the equal-weight group mean."""
    arr = np.asarray(beats, dtype=np.float64)
    sids = np.asarray(subject_ids)
    if len(arr) != len(sids) or len(arr) == 0:
        raise ValueError("`beats` and `subject_ids` must have identical non-zero length.")
    per_subj = [arr[sids == s].mean(axis=0) for s in np.unique(sids)]
    return np.mean(per_subj, axis=0).astype(np.float32)


def summarize_paired_v5_differences(
    t_ms: np.ndarray,
    pl_v5: np.ndarray,
    cb_v5: np.ndarray,
) -> dict[str, float]:
    """Compute paired upslope maximum difference (164-260 ms) and 304 ms downslope difference."""
    t = np.asarray(t_ms, dtype=float)
    diff = np.asarray(cb_v5, dtype=float) - np.asarray(pl_v5, dtype=float)
    m_up = (t >= 164.0) & (t <= 260.0)
    idx_up = int(np.where(m_up)[0][int(np.argmax(diff[m_up]))])
    idx_304 = int(np.argmin(np.abs(t - 304.0)))
    return {
        "max_upslope_diff_mV": float(diff[idx_up]),
        "max_upslope_t_ms": float(t[idx_up]),
        "downslope_304ms_diff_mV": float(diff[idx_304]),
        "downslope_t_ms": float(t[idx_304]),
    }
