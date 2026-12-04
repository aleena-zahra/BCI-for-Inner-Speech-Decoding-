"""EEGMamba / Criss-Cross Spatial-Temporal EEG Foundation Wrapper for Voice BCI.

Inspired by Wang et al. (2025), EEGMamba & CBraMod
(https://github.com/wjq-learning/EEGMamba).

Key properties:
1. Handles variable channel counts and trial lengths out of the box using
   dual Time + Spectral (rFFT) patch tokenization.
2. Uses Criss-Cross Spatial-Temporal blocks:
   - Spatial branch: Multi-head attention across channels per time patch.
   - Temporal branch: Pure-PyTorch Mamba-style gated selective temporal mixing
     (works natively on Windows CPU/GPU without Linux-only ``mamba_ssm`` CUDA kernels).
3. Exposes ``extract_features()`` for UMAP/t-SNE/Silhouette latent auditing.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from voice.models.base import BaseEEGModel
from voice.models.layers import RevIN


class PurePyTorchMambaMixer(nn.Module):
    """Windows/CPU-safe selective gated depthwise state-space temporal mixer."""

    def __init__(self, d_model: int, d_conv: int = 4, dropout: float = 0.2):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.dw_conv = nn.Conv1d(
            d_model, d_model, kernel_size=d_conv, padding=d_conv // 2, groups=d_model
        )
        self.dt_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, seq_len, d_model)
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_conv = self.dw_conv(u.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        u_act = F.silu(u_conv)
        # Input-dependent selective decay gate along temporal sequence
        decay = torch.sigmoid(self.dt_proj(u_act))
        mixed = u_act * decay * F.silu(gate)
        return self.dropout(self.out_proj(mixed))


class CrissCrossEEGBlock(nn.Module):
    """Parallel spatial attention (across channels) + temporal Mamba mixer (across patches)."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for criss-cross splitting")
        half = d_model // 2
        heads = max(1, min(n_heads, half))
        while half % heads != 0:
            heads -= 1

        self.norm1 = nn.LayerNorm(d_model)
        self.spatial_attn = nn.MultiheadAttention(half, heads, dropout=dropout, batch_first=True)
        self.temporal_mamba = PurePyTorchMambaMixer(half, d_conv=3, dropout=dropout)
        self.merge = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, n_patches, d_model)
        batch, channels, n_patches, d_model = x.shape
        half = d_model // 2
        normed = self.norm1(x)
        x_spatial, x_temporal = normed[..., :half], normed[..., half:]

        # 1. Spatial criss-cross: attend across channels for every time patch
        s_in = x_spatial.permute(0, 2, 1, 3).reshape(batch * n_patches, channels, half)
        s_out, _ = self.spatial_attn(s_in, s_in, s_in, need_weights=False)
        s_out = s_out.reshape(batch, n_patches, channels, half).permute(0, 2, 1, 3)

        # 2. Temporal criss-cross: selective Mamba scan across time patches for every channel
        t_in = x_temporal.reshape(batch * channels, n_patches, half)
        t_out = self.temporal_mamba(t_in).reshape(batch, channels, n_patches, half)

        combined = self.drop(self.merge(torch.cat([s_out, t_out], dim=-1)))
        x = x + combined
        x = x + self.ffn(self.norm2(x))
        return x


class EEGMamba(BaseEEGModel):
    """EEGMamba / Criss-Cross frequency-patch foundation model for Voice BCI."""

    def __init__(
        self,
        n_classes: int = 4,
        n_channels: int = 64,
        n_timepoints: int = 256,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        patch_len: int | None = None,
        dropout_rate: float = 0.2,
        use_revin: bool = False,
    ):
        super().__init__(n_classes=n_classes, n_channels=n_channels, n_timepoints=n_timepoints)
        self.d_model = int(d_model)
        self.feature_dim = self.d_model
        if patch_len is None:
            if n_timepoints >= 384:
                self.patch_len = 128
            elif n_timepoints >= 256:
                self.patch_len = 64
            else:
                self.patch_len = max(16, n_timepoints // 4)
        else:
            self.patch_len = max(8, min(int(patch_len), n_timepoints))

        self.revin = RevIN(n_channels) if use_revin else nn.Identity()

        # Dual Time + Spectral-Magnitude patch projection
        n_freqs = self.patch_len // 2 + 1
        self.time_proj = nn.Linear(self.patch_len, self.d_model)
        self.freq_proj = nn.Linear(n_freqs, self.d_model)
        self.patch_norm = nn.LayerNorm(self.d_model)

        self.blocks = nn.ModuleList(
            [CrissCrossEEGBlock(self.d_model, n_heads=n_heads, dropout=dropout_rate) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.d_model, n_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.n_channels:
            raise ValueError(
                f"EEGMamba expects (batch, {self.n_channels}, time) EEG tensors, got {tuple(x.shape)}"
            )
        x = self.revin(x)
        batch, channels, time = x.shape
        rem = time % self.patch_len
        if rem != 0:
            x = F.pad(x, (0, self.patch_len - rem))
        n_patches = x.shape[-1] // self.patch_len
        patches = x.reshape(batch, channels, n_patches, self.patch_len)

        # Combine time-domain and frequency-magnitude patch representations
        time_emb = self.time_proj(patches)
        freq_mag = torch.abs(torch.fft.rfft(patches, dim=-1))
        freq_emb = self.freq_proj(freq_mag)
        h = self.patch_norm(time_emb + freq_emb)

        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)
        # Global spatial-temporal average pooling -> (batch, d_model)
        return h.mean(dim=(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
