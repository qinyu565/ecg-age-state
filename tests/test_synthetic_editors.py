"""Unit tests for synthetic median-beat and raw 10-second ECG waveform editors."""

from __future__ import annotations

import unittest

import numpy as np

from ecg_age_state.beat_extraction import T_MS
from ecg_age_state.delineation import measure_t_line
from ecg_age_state.synthetic_editors import (
    edit_halfwidth_local,
    edit_halfwidth_whole_beat,
    edit_raw10s_halfwidth,
    edit_raw10s_jt,
    edit_three_segment_jt,
    is_raw10s_jt_feasible,
    plan_raw10s_jt_beats,
)


def _make_synthetic_beat() -> tuple[np.ndarray, dict[str, float]]:
    """Construct a clean, physiological 250-sample median beat with known fiducials."""
    t = T_MS
    p_wave = 0.12 * np.exp(-0.5 * ((t + 140.0) / 22.0) ** 2)
    qrs = (
        -0.12 * np.exp(-0.5 * ((t + 24.0) / 7.0) ** 2)
        + 1.10 * np.exp(-0.5 * (t / 10.0) ** 2)
        - 0.22 * np.exp(-0.5 * ((t - 26.0) / 8.0) ** 2)
    )
    t_wave = 0.35 * np.exp(-0.5 * ((t - 270.0) / 42.0) ** 2)
    beat = (p_wave + qrs + t_wave).astype(np.float64)
    fid = {
        "Pon": -190.0,
        "Poff": -90.0,
        "Qon": -44.0,
        "Qoff": 48.0,
        "Ton": 160.0,
        "Toff": 392.0,
    }
    return beat, fid


class TestSyntheticEditors(unittest.TestCase):
    def setUp(self) -> None:
        self.beat, self.fid = _make_synthetic_beat()
        self.meas = measure_t_line(self.beat, self.fid)
        self.assertEqual(self.meas["sign"], 1)

    def test_whole_beat_identity_and_direction(self) -> None:
        y_id = edit_halfwidth_whole_beat(self.beat, self.fid, self.meas, w=1.0)
        np.testing.assert_allclose(y_id, self.beat, atol=1e-12)

        hw0 = self.meas["tpk"] - self.meas["h1"]
        y_wide = edit_halfwidth_whole_beat(self.beat, self.fid, self.meas, w=1.25)
        y_narr = edit_halfwidth_whole_beat(self.beat, self.fid, self.meas, w=0.75)
        m_wide = measure_t_line(y_wide, self.fid, sign=1)
        m_narr = measure_t_line(y_narr, self.fid, sign=1)
        self.assertGreater(m_wide["tpk"] - m_wide["h1"], hw0 + 4.0)
        self.assertLess(m_narr["tpk"] - m_narr["h1"], hw0 - 4.0)

    def test_local_editor_identity_and_strict_outside_preservation(self) -> None:
        y_id = edit_halfwidth_local(self.beat, self.fid, self.meas, w=1.0)
        np.testing.assert_allclose(y_id, self.beat, atol=1e-12)

        outside = (T_MS <= self.fid["Ton"]) | (T_MS >= self.meas["tpk"])
        for w in (0.70, 1.30):
            y_ed = edit_halfwidth_local(self.beat, self.fid, self.meas, w=w)
            np.testing.assert_allclose(y_ed[outside], self.beat[outside], atol=1e-12)
            m_ed = measure_t_line(y_ed, self.fid, sign=1)
            hw0 = self.meas["tpk"] - self.meas["h1"]
            if w > 1.0:
                self.assertGreater(m_ed["tpk"] - m_ed["h1"], hw0 + 4.0)
            else:
                self.assertLess(m_ed["tpk"] - m_ed["h1"], hw0 - 4.0)

    def test_three_segment_identity(self) -> None:
        for mode in ("compress", "shift"):
            y_id = edit_three_segment_jt(
                self.beat,
                self.fid,
                self.meas["h1"],
                self.meas["tpk"],
                0.0,
                0.0,
                0.0,
                tail_mode=mode,
            )
            np.testing.assert_allclose(y_id, self.beat, atol=1e-12)

    def test_raw10s_halfwidth_and_einthoven_invariance(self) -> None:
        fs = 500.0
        tt = np.arange(5000, dtype=np.float64) * (1000.0 / fs)
        anchors = np.arange(800.0, 9200.0, 900.0)
        lead_i = np.zeros_like(tt)
        lead_iii = np.zeros_like(tt)
        for r in anchors:
            rel = tt - r
            lead_i += 0.8 * np.exp(-0.5 * (rel / 10.0) ** 2) + 0.20 * np.exp(-0.5 * ((rel - 270.0) / 42.0) ** 2)
            lead_iii += 0.3 * np.exp(-0.5 * (rel / 10.0) ** 2) + 0.15 * np.exp(-0.5 * ((rel - 270.0) / 42.0) ** 2)
        sig = np.zeros((12, 5000), dtype=np.float64)
        sig[0] = lead_i
        sig[2] = lead_iii
        sig[1] = lead_i + lead_iii  # Einthoven's law: II = I + III
        for k in range(3, 12):
            sig[k] = 0.5 * sig[1]

        out_id, n_ed = edit_raw10s_halfwidth(sig, anchors, self.fid, self.meas, w=1.0, fs=fs)
        self.assertEqual(n_ed, len(anchors))
        np.testing.assert_allclose(out_id, sig, atol=1e-12)

        out_w, _ = edit_raw10s_halfwidth(sig, anchors, self.fid, self.meas, w=1.25, fs=fs)
        # Einthoven's law holds because all 12 leads share the identical linear spline time warp
        np.testing.assert_allclose(out_w[1], out_w[0] + out_w[2], atol=1e-11)

        # Samples strictly outside all [r + Ton, r + Toff] windows remain untouched
        in_any_t = np.zeros(len(tt), dtype=bool)
        for r in anchors:
            in_any_t |= (tt >= r + self.fid["Ton"]) & (tt <= r + self.fid["Toff"])
        np.testing.assert_allclose(out_w[:, ~in_any_t], sig[:, ~in_any_t], atol=1e-12)

    def test_raw10s_jt_feasibility_and_identity(self) -> None:
        fs = 500.0
        tt = np.arange(5000, dtype=np.float64) * (1000.0 / fs)
        anchors = np.arange(800.0, 9200.0, 900.0)
        sig = np.zeros((12, 5000), dtype=np.float64)
        for r in anchors:
            rel = tt - r
            sig[:] += 0.3 * np.exp(-0.5 * ((rel - 270.0) / 40.0) ** 2)

        plan, _ = plan_raw10s_jt_beats(anchors, self.fid)
        self.assertTrue(is_raw10s_jt_feasible(plan, self.fid, 22.5))
        np.testing.assert_allclose(edit_raw10s_jt(sig, plan, self.fid, 0.0, fs=fs), sig, atol=1e-12)
        out_jt = edit_raw10s_jt(sig, plan, self.fid, 22.5, fs=fs)
        # Strictly before first edited Qoff remains untouched
        first_qoff = plan[0][0] + self.fid["Qoff"]
        np.testing.assert_allclose(out_jt[:, tt < first_qoff], sig[:, tt < first_qoff], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
