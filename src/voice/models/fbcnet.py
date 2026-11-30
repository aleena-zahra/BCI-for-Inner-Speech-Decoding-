"""FBCNet (Filter-Bank Convolutional Network) wrapped for Voice BCI.

Based on Mane et al. (2021), "FBCNet: A Multi-view Convolutional Neural Network
for Brain-Computer Interface" (https://github.com/ravikiran-mane/FBCNet).

Accepts standard ``(batch, channels, time)`` EEG tensors directly:
1. Applies an internal multi-band FFT filter bank (mu/beta/gamma bands,
   automatically clamped below Nyquist for any sampling rate).
2. Extracts band-specific spatial filters via depthwise-grouped convolutions
   with max-norm constraints (SCB).
3. Aggregates temporal dynamics via segmented Log-Variance pooling.
4. Exposes ``extract_features()`` for UMAP/t-SNE/Silhouette latent auditing.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from voice.models.base import BaseEEGModel
from voice.models.eegnet import Conv2dWithConstraint
from voice.models.layers import RevIN


DEFAULT_FBCNET_BANDS: tuple[tuple[float, float], ...] = (
    (4.0, 8.0),    # Theta
    (8.0, 12.0),   # Mu / Alpha
    (12.0, 16.0),  # Low Beta
    (16.0, 20.0),  # Mid Beta 1
    (20.0, 24.0),  # Mid Beta 2
    (24.0, 28.0),  # High Beta 1
    (28.0, 32.0),  # High Beta 2
    (32.0, 36.0),  # Low Gamma 1
    (36.0, 40.0),  # Low Gamma 2
)


class LinearWithConstraint(nn.Linear):
    """Linear layer with FBCNet max-norm weight regularization."""

    def __init__(self, *args, max_norm: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.max_norm is not None:
            with torch.no_grad():
                self.weight.copy_(
                    torch.renorm(self.weight, p=2, dim=0, maxnorm=self.max_norm)
                )
        return super().forward(x)


class SpectralFilterBank(nn.Module):
    """Differentiable zero-phase multi-band frequency filter bank using rFFT."""

    def __init__(
        self,
        n_timepoints: int,
        sfreq: float = 250.0,
        bands: tuple[tuple[float, float], ...] = DEFAULT_FBCNET_BANDS,
    ):
        super().__init__()
        nyquist = max(2.0, float(sfreq) / 2.0)
        freqs = torch.fft.rfftfreq(n_timepoints, d=1.0 / max(1.0, float(sfreq)))
        masks = []
        for low, high in bands:
            # Clamp bands safely below Nyquist so any sfreq works without empty masks
            lo = min(low, nyquist * 0.85)
            hi = min(high, nyquist * 0.98)
            if hi <= lo:
                lo = max(0.5, nyquist * 0.1)
                hi = nyquist * 0.95
            mask = ((freqs >= lo) & (freqs <= hi)).to(torch.float32)
            if mask.sum() == 0:
                nearest = int(torch.argmin(torch.abs(freqs - (lo + hi) / 2.0)))
                mask[nearest] = 1.0
            masks.append(mask)
        # Shape: (1, n_bands, 1, n_freqs)
        self.register_buffer("masks", torch.stack(masks, dim=0).unsqueeze(0).unsqueeze(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform ``(batch, channels, time)`` -> ``(batch, n_bands, channels, time)``."""
        spectrum = torch.fft.rfft(x, dim=-1).unsqueeze(1)
        filtered = spectrum * self.masks
        return torch.fft.irfft(filtered, n=x.shape[-1], dim=-1)


class LogVarLayer(nn.Module):
    """FBCNet segmented temporal log-variance pooling."""

    def __init__(self, stride_factor: int = 4):
        super().__init__()
        self.stride_factor = max(1, int(stride_factor))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, features, 1, time)
        batch, feat, _, time = x.shape
        segments = min(self.stride_factor, time)
        usable = (time // segments) * segments
        trimmed = x[..., :usable].reshape(batch, feat, segments, usable // segments)
        variance = torch.var(trimmed, dim=-1, unbiased=False)
        return torch.log(torch.clamp(variance, min=1e-6))


class FBCNet(BaseEEGModel):
    """Filter-Bank Convolutional Network adapted to the Voice unified contract."""

    def __init__(
        self,
        n_classes: int = 4,
        n_channels: int = 64,
        n_timepoints: int = 256,
        sfreq: float = 250.0,
        m: int = 32,
        stride_factor: int = 4,
        bands: tuple[tuple[float, float], ...] = DEFAULT_FBCNET_BANDS,
        dropout_rate: float = 0.25,
        use_revin: bool = False,
    ):
        super().__init__(n_classes=n_classes, n_channels=n_channels, n_timepoints=n_timepoints)
        self.sfreq = float(sfreq)
        self.n_bands = len(bands)
        self.m = int(m)
        self.stride_factor = max(1, int(stride_factor))
        self.revin = RevIN(n_channels) if use_revin else nn.Identity()
        self.filter_bank = SpectralFilterBank(n_timepoints, sfreq=self.sfreq, bands=bands)

        # Spatial Convolution Block (SCB): m spatial filters per frequency band
        self.scb = nn.Sequential(
            Conv2dWithConstraint(
                self.n_bands,
                self.m * self.n_bands,
                kernel_size=(n_channels, 1),
                groups=self.n_bands,
                max_norm=2.0,
                bias=False,
            ),
            nn.BatchNorm2d(self.m * self.n_bands),
            nn.SiLU(),
        )
        self.temporal_layer = LogVarLayer(stride_factor=self.stride_factor)
        self.dropout = nn.Dropout(dropout_rate)

        with torch.no_grad():
            sample_feat = self.extract_features(torch.zeros(1, n_channels, n_timepoints))
        self.feature_dim = int(sample_feat.shape[-1])
        self.classifier = LinearWithConstraint(self.feature_dim, n_classes, max_norm=0.5)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract multi-band log-variance embeddings ``(batch, feature_dim)``."""
        if x.ndim == 3:
            if x.shape[1] != self.n_channels:
                raise ValueError(
                    f"FBCNet expects (batch, {self.n_channels}, time) EEG tensors, got {tuple(x.shape)}"
                )
            x = self.revin(x)
            x = self.filter_bank(x)
        elif x.ndim == 4:
            if x.shape[1] != self.n_bands or x.shape[2] != self.n_channels:
                raise ValueError(
                    f"FBCNet 4D input expects (batch, {self.n_bands}, {self.n_channels}, time)"
                )
        else:
            raise ValueError("FBCNet expects 3D (batch, channels, time) or 4D filter-bank tensors")

        x = self.scb(x)
        x = self.temporal_layer(x)
        return x.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.dropout(self.extract_features(x))
        return self.classifier(features)
