"""Unit tests for USSTDB beat extraction boundaries, physiological RR filtering, and chronological pairing."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from ecg_age_state.beat_extraction import (
    FS_RAW,
    extract_usstdb_lead2_median,
    pair_usstdb_chronological,
)


def _make_synthetic_ecg_500hz(n_samples: int, r_positions: list[int]) -> np.ndarray:
    """Create a clean 500 Hz synthetic Lead II signal with narrow R spikes at `r_positions`."""
    t = np.arange(n_samples, dtype=np.float64)
    sig = np.zeros(n_samples, dtype=np.float64)
    for rp in r_positions:
        sig += 1.2 * np.exp(-0.5 * ((t - rp) / 4.0) ** 2)
        sig += 0.3 * np.exp(-0.5 * ((t - (rp + 130.0)) / 22.0) ** 2)
    return sig


class TestUsstdbExtractionAndPairing(unittest.TestCase):
    def test_rejects_sub_300ms_rr_intervals(self) -> None:
        # Both 250 ms (125 samples) and 270 ms (135 samples, surviving the >250 ms monotonic
        # guard so all 3 beats are sliced) violate the 300-1,600 ms physiological RR rule.
        for step_samp, exp_beats in ((125, None), (135, 3)):
            r_pos = [1000, 1000 + step_samp, 1000 + 2 * step_samp]
            sig = _make_synthetic_ecg_500hz(3000, r_pos)
            iso, med, n_beats, rr_ms, _ = extract_usstdb_lead2_median(
                sig,
                sections=[(0, 3000)],
                rpeaks_by_seg={0: r_pos},
                rpeaks_are_local=True,
            )
            self.assertIsNone(iso)
            self.assertIsNone(med)
            self.assertTrue(np.isnan(rr_ms))
            if exp_beats is not None:
                self.assertEqual(n_beats, exp_beats)

    def test_respects_clean_section_bounds_and_extracts_valid_beats(self) -> None:
        # Section starts at sample 500 and ends at 3000; 4 beats at 800 ms RR (400 samples).
        # Local peak at 100 lies within 400 ms (200 samples) of section start and must be excluded;
        # the remaining 3 beats lie strictly inside [500, 3000] with 3 valid RR intervals.
        s0, s1 = 500, 3000
        local_r = [100, 500, 900, 1300]
        global_r = [s0 + p for p in local_r]
        sig = _make_synthetic_ecg_500hz(4000, global_r)
        iso, med, n_beats, rr_ms, qual = extract_usstdb_lead2_median(
            sig,
            sections=[(s0, s1)],
            rpeaks_by_seg={0: local_r},
            rpeaks_are_local=True,
        )
        self.assertIsNotNone(iso)
        self.assertIsNotNone(med)
        self.assertEqual(n_beats, 3)
        self.assertAlmostEqual(rr_ms, 800.0, delta=4.0)
        self.assertGreater(qual, 0.95)
        self.assertEqual(iso.shape, (250,))

    def test_chronological_pairing_preserves_direction_when_post_hr_drops(self) -> None:
        # Subject S01 has higher HR after squats; subject S02 has LOWER HR after squats.
        # Chronological pairing must preserve pre -> post order for both participants.
        reg = pd.DataFrame(
            [
                {"bed_number": "S01", "ecg_data_file": "20230101_090000_S01.w", "sex": "M"},
                {"bed_number": "S01", "ecg_data_file": "20230101_090500_S01.w", "sex": "M"},
                {"bed_number": "S02", "ecg_data_file": "20230101_091000_S02.w", "sex": "F"},
                {"bed_number": "S02", "ecg_data_file": "20230101_091500_S02.w", "sex": "F"},
            ]
        )
        hr_by_file = {
            "20230101_090000_S01.w": 72.0,
            "20230101_090500_S01.w": 98.0,
            "20230101_091000_S02.w": 86.0,
            "20230101_091500_S02.w": 79.0,  # HR decreased after exercise
        }
        pairs = pair_usstdb_chronological(reg, set(hr_by_file))
        self.assertEqual(len(pairs), 2)
        by_id = {p["bed_number"]: p for p in pairs}

        self.assertEqual(by_id["S01"]["pre_file"], "20230101_090000_S01.w")
        self.assertEqual(by_id["S01"]["post_file"], "20230101_090500_S01.w")
        self.assertGreater(hr_by_file[by_id["S01"]["post_file"]] - hr_by_file[by_id["S01"]["pre_file"]], 0.0)

        self.assertEqual(by_id["S02"]["pre_file"], "20230101_091000_S02.w")
        self.assertEqual(by_id["S02"]["post_file"], "20230101_091500_S02.w")
        self.assertLess(hr_by_file[by_id["S02"]["post_file"]] - hr_by_file[by_id["S02"]["pre_file"]], 0.0)


if __name__ == "__main__":
    unittest.main()
