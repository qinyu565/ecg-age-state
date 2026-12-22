"""1D ResNet architecture for 12-lead ECG age estimation (Lima et al., Nat Commun 2021).

Adapted without architectural modification from:
  https://github.com/antonior92/ecg-age-prediction (MIT License)

Upstream copyright notice:
  Copyright (c) 2021 Emilly M Lima and Antônio H Ribeiro
  Full upstream MIT License text is preserved in `THIRD_PARTY_LICENSES.md`.

Reference:
  Lima EM, Ribeiro AH, Paixao GMM, et al. Deep neural network-estimated
  electrocardiographic age as a mortality predictor. Nat Commun. 2021;12:5117.
  Pretrained weights (Zenodo v1.0.0, CC BY 4.0): https://doi.org/10.5281/zenodo.4892365
"""

import numpy as np
import torch.nn as nn


def _padding(downsample: int, kernel_size: int) -> int:
    """Compute required padding."""
    return max(0, int(np.floor((kernel_size - downsample + 1) / 2)))


def _downsample(n_samples_in: int, n_samples_out: int) -> int:
    """Compute integer downsample factor between consecutive blocks."""
    downsample = int(n_samples_in // n_samples_out)
    if downsample < 1:
        raise ValueError("Number of samples should always decrease.")
    if n_samples_in % n_samples_out != 0:
        raise ValueError(
            "Number of samples for two consecutive blocks should decrease by an integer factor."
        )
    return downsample


class ResBlock1d(nn.Module):
    """Residual network unit for 1D ECG signals."""

    def __init__(
        self,
        n_filters_in: int,
        n_filters_out: int,
        downsample: int,
        kernel_size: int,
        dropout_rate: float,
    ) -> None:
        if kernel_size % 2 == 0:
            raise ValueError("Only odd values for `kernel_size` are supported.")
        super().__init__()
        padding = _padding(1, kernel_size)
        self.conv1 = nn.Conv1d(n_filters_in, n_filters_out, kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(n_filters_out)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)
        padding = _padding(downsample, kernel_size)
        self.conv2 = nn.Conv1d(
            n_filters_out, n_filters_out, kernel_size, stride=downsample, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(n_filters_out)
        self.dropout2 = nn.Dropout(dropout_rate)

        skip_layers = []
        if downsample > 1:
            skip_layers.append(nn.MaxPool1d(downsample, stride=downsample))
        if n_filters_in != n_filters_out:
            skip_layers.append(nn.Conv1d(n_filters_in, n_filters_out, 1, bias=False))
        self.skip_connection = nn.Sequential(*skip_layers) if skip_layers else None

    def forward(self, x, y):
        if self.skip_connection is not None:
            y = self.skip_connection(y)
        x = self.dropout1(self.relu(self.bn1(self.conv1(x))))
        x = self.conv2(x)
        x += y
        y = x
        x = self.dropout2(self.relu(self.bn2(x)))
        return x, y


class ResNet1d(nn.Module):
    """Residual network for 12-lead 10-second ECG signals (400 Hz, padded to 4,096 samples)."""

    def __init__(self, input_dim, blocks_dim, n_classes: int, kernel_size: int = 17, dropout_rate: float = 0.8):
        super().__init__()
        n_filters_in, n_filters_out = input_dim[0], blocks_dim[0][0]
        n_samples_in, n_samples_out = input_dim[1], blocks_dim[0][1]
        downsample = _downsample(n_samples_in, n_samples_out)
        padding = _padding(downsample, kernel_size)
        self.conv1 = nn.Conv1d(
            n_filters_in, n_filters_out, kernel_size, bias=False, stride=downsample, padding=padding
        )
        self.bn1 = nn.BatchNorm1d(n_filters_out)

        self.res_blocks = []
        for i, (n_filters, n_samples) in enumerate(blocks_dim):
            n_filters_in, n_filters_out = n_filters_out, n_filters
            n_samples_in, n_samples_out = n_samples_out, n_samples
            downsample = _downsample(n_samples_in, n_samples_out)
            resblk1d = ResBlock1d(n_filters_in, n_filters_out, downsample, kernel_size, dropout_rate)
            self.add_module(f"resblock1d_{i}", resblk1d)
            self.res_blocks.append(resblk1d)

        n_filters_last, n_samples_last = blocks_dim[-1]
        self.lin = nn.Linear(n_filters_last * n_samples_last, n_classes)
        self.n_blk = len(blocks_dim)

    def forward(self, x):
        x = self.bn1(self.conv1(x))
        y = x
        for blk in self.res_blocks:
            x, y = blk(x, y)
        x = x.view(x.size(0), -1)
        return self.lin(x)
