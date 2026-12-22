"""Unit tests for raised-cosine segment masks, exact Shapley attribution, and T-wave counterfactuals."""

from __future__ import annotations

import unittest

from pathlib import Path

import numpy as np

from ecg_age_state.beat_extraction import T_MS
from ecg_age_state.dissection import (
    RAMP_MS,
    SEG3_CUTS,
    SEG6_CUTS,
    build_partition_masks,
    build_twave_counterfactuals,
    compose_subset_waveforms,
    decompose_shapley_predictions,
    precompute_shapley_subsets,
    subject_averaged_mean_beat,
    summarize_paired_v5_differences,
    twave_baseline_and_peak,
)
from ecg_age_state.paths import RESULTS_ROOT


def _nonlinear_dummy_model(x: np.ndarray) -> np.ndarray:
    """Strongly nonlinear deterministic scalar model over `(N, 1, L)` beats."""
    w = x[:, 0, :].astype(np.float64)
    p1 = np.mean(w[:, :60], axis=1)
    p2 = np.mean(w[:, 60:140] ** 2, axis=1)
    p3 = np.sin(3.0 * np.mean(w[:, 140:], axis=1))
    return 10.0 * p1 + 5.0 * p2 + 7.0 * p3 + 4.0 * p1 * p3


class TestDissectionMath(unittest.TestCase):
    def test_partition_of_unity_3_and_6_segments(self) -> None:
        for cuts in (SEG3_CUTS, SEG6_CUTS):
            masks = build_partition_masks(T_MS, cuts, ramp_ms=RAMP_MS)
            self.assertEqual(masks.shape, (len(cuts) + 1, len(T_MS)))
            self.assertGreaterEqual(float(masks.min()), -1e-7)
            self.assertLessEqual(float(masks.max()), 1.0 + 1e-7)
            np.testing.assert_allclose(masks.sum(axis=0), 1.0, atol=1e-6)

    def test_exact_shapley_efficiency_on_nonlinear_model(self) -> None:
        rng = np.random.default_rng(123)
        beats_a = rng.normal(0.0, 0.25, size=(5, len(T_MS))).astype(np.float32)
        beats_b = rng.normal(0.1, 0.30, size=(5, len(T_MS))).astype(np.float32)

        for cuts in (SEG3_CUTS, SEG6_CUTS):
            k_seg = len(cuts) + 1
            masks = build_partition_masks(T_MS, cuts, ramp_ms=RAMP_MS)
            bits, weights = precompute_shapley_subsets(k_seg)
            composed = compose_subset_waveforms(beats_a, beats_b, masks, bits)
            self.assertEqual(composed.shape, (5 * (1 << k_seg), 1, len(T_MS)))

            preds = _nonlinear_dummy_model(composed)
            res = decompose_shapley_predictions(preds, n_pairs=5, shapley_weights=weights)
            # Exact efficiency axiom: sum_k phi_k == f(B) - f(A)
            np.testing.assert_allclose(res["shapley"].sum(axis=1), res["total"], atol=1e-11)

    def test_null_player_property_when_segment_identical(self) -> None:
        t = T_MS
        beat_a = (0.3 * np.exp(-0.5 * ((t - 260.0) / 40.0) ** 2)).astype(np.float32)
        beat_b = beat_a.copy()
        # Perturb only inside segment 0 (well before -48 - RAMP_MS)
        beat_b[t < -100.0] += 0.25

        masks = build_partition_masks(T_MS, SEG3_CUTS, ramp_ms=RAMP_MS)
        bits, weights = precompute_shapley_subsets(3)
        composed = compose_subset_waveforms(beat_a[None, :], beat_b[None, :], masks, bits)
        res = decompose_shapley_predictions(_nonlinear_dummy_model(composed), n_pairs=1, shapley_weights=weights)
        # Segments 1 and 2 are strictly unchanged -> exact 0 Shapley attribution
        self.assertAlmostEqual(float(res["shapley"][0, 1]), 0.0, places=10)
        self.assertAlmostEqual(float(res["shapley"][0, 2]), 0.0, places=10)
        self.assertAlmostEqual(float(res["shapley"][0, 0]), float(res["total"][0]), places=10)

    def test_twave_counterfactuals_outside_preservation_and_amp_matching(self) -> None:
        t = T_MS
        qrs = 1.0 * np.exp(-0.5 * (t / 10.0) ** 2)
        a = (qrs + 0.30 * np.exp(-0.5 * ((t - 260.0) / 38.0) ** 2)).astype(np.float32)
        b = (qrs + 0.21 * np.exp(-0.5 * ((t - 284.0) / 48.0) ** 2)).astype(np.float32)

        cf, stats = build_twave_counterfactuals(a[None, :], b[None, :], t_ms=t)
        self.assertGreater(stats["mean_dtpk_ms"], 15.0)
        self.assertLess(stats["mean_amp_ratio"], 0.85)

        outside = (t <= 156.0 - RAMP_MS) | (t >= 428.0 + RAMP_MS)
        for name, arr in cf.items():
            np.testing.assert_allclose(arr[0, outside], a[outside], atol=1e-6, err_msg=f"{name} leaked outside T")

        _, _, amp_a = twave_baseline_and_peak(a, t)
        _, _, amp_matched = twave_baseline_and_peak(cf["shape_time_no_amp"][0], t)
        self.assertAlmostEqual(amp_matched, amp_a, delta=0.015)

    def test_subject_averaged_mean_beat_equal_subject_weights(self) -> None:
        # Subject 1 has 3 replicates of value 1.0; subject 2 has 1 replicate of value 3.0.
        # Equal subject-level mean must be 2.0 (not replicate-weighted 1.5).
        beats = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [3.0, 6.0]], dtype=np.float32)
        sids = np.array([101, 101, 101, 202])
        mean_b = subject_averaged_mean_beat(beats, sids)
        np.testing.assert_allclose(mean_b, np.array([2.0, 4.0], dtype=np.float32), atol=1e-6)

    def test_bundled_fig6d_mean_beats_paired_arm_regression(self) -> None:
        npz_path = Path(RESULTS_ROOT) / "figure_inputs/fig6d_mean_beats.npz"
        beats = np.load(npz_path)
        for key in (
            "t_ms",
            "Mexi_pl_v5",
            "Mexi_cb_v5",
            "Mexi_pl_ii",
            "Mexi_cb_ii",
            "Lido_pl_v5",
            "Lido_cb_v5",
            "Lido_pl_ii",
            "Lido_cb_ii",
        ):
            self.assertIn(key, beats)

        # Each arm must retain its own paired placebo waveform (n = 19 vs n = 18)
        self.assertFalse(np.allclose(beats["Mexi_pl_v5"], beats["Lido_pl_v5"]))

        mx = summarize_paired_v5_differences(beats["t_ms"], beats["Mexi_pl_v5"], beats["Mexi_cb_v5"])
        ld = summarize_paired_v5_differences(beats["t_ms"], beats["Lido_pl_v5"], beats["Lido_cb_v5"])
        self.assertAlmostEqual(mx["max_upslope_diff_mV"], 0.048845, places=4)
        self.assertAlmostEqual(mx["max_upslope_t_ms"], 212.0, places=1)
        self.assertAlmostEqual(mx["downslope_304ms_diff_mV"], -0.002514, places=4)
        self.assertAlmostEqual(ld["max_upslope_diff_mV"], 0.027386, places=4)
        self.assertAlmostEqual(ld["max_upslope_t_ms"], 216.0, places=1)
        self.assertAlmostEqual(ld["downslope_304ms_diff_mV"], 0.036428, places=4)


if __name__ == "__main__":
    unittest.main()
