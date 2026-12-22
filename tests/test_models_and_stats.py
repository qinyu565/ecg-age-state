"""Unit tests for neural network architectures and core statistical utilities."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from ecg_age_state.models import build_cnn, build_resnet
from ecg_age_state.stats_utils import holm_adjust, origin_slope_per_10ms, tost_equivalence
from ecg_age_state.vendor_lima_resnet import ResNet1d


class TestModelsAndStats(unittest.TestCase):
    def test_single_lead_cnn_and_resnet_shapes_and_sizes(self) -> None:
        x = torch.randn(4, 1, 250)
        cnn = build_cnn(mean=55.0, sd=15.0).eval()
        res = build_resnet(mean=55.0, sd=15.0).eval()
        with torch.inference_mode():
            y_cnn = cnn(x)
            y_res = res(x)
        self.assertEqual(tuple(y_cnn.shape), (4,))
        self.assertEqual(tuple(y_res.shape), (4,))
        self.assertTrue(torch.isfinite(y_cnn).all())
        self.assertTrue(torch.isfinite(y_res).all())

        n_cnn = sum(p.numel() for p in cnn.parameters())
        n_res = sum(p.numel() for p in res.parameters())
        self.assertTrue(300_000 < n_cnn < 450_000, f"Unexpected CNN params: {n_cnn}")
        self.assertTrue(2_500_000 < n_res < 3_500_000, f"Unexpected ResNet params: {n_res}")

    def test_lima_resnet1d_forward_shape(self) -> None:
        blocks = [(64, 4096), (128, 1024), (196, 256), (256, 64), (320, 16)]
        net = ResNet1d(input_dim=(12, 4096), blocks_dim=blocks, n_classes=1, kernel_size=17, dropout_rate=0.5).eval()
        x = torch.randn(2, 12, 4096)
        with torch.inference_mode():
            y = net(x)
        self.assertEqual(tuple(y.shape), (2, 1))
        self.assertTrue(torch.isfinite(y).all())

    def test_origin_slope_per_10ms(self) -> None:
        dx = np.array([-20.0, -10.0, 10.0, 20.0])
        dy = 0.25 * dx  # 2.5 years per 10 ms
        slope = float(origin_slope_per_10ms(dx, dy))
        self.assertAlmostEqual(slope, 2.5, places=12)

    def test_holm_adjust_step_down(self) -> None:
        adj = holm_adjust([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02], atol=1e-12)

    def test_tost_equivalence(self) -> None:
        rng = np.random.default_rng(7)
        small = rng.normal(0.0, 0.2, size=50)
        large = rng.normal(2.5, 0.2, size=50)
        self.assertTrue(tost_equivalence(small, margin=1.0)["equivalent"])
        self.assertFalse(tost_equivalence(large, margin=1.0)["equivalent"])


if __name__ == "__main__":
    unittest.main()
