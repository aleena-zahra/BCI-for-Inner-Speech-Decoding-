"""LaBraM (Large Brain Model) foundation-model wrapper for Voice BCI.

Based on Jiang et al. (ICLR 2024), "Large Brain Model for Learning Generic
Representations with Tremendous EEG Data in BCI"
(https://github.com/935963004/LaBraM).

Adapts standard ``(batch, channels, time)`` EEG signals into:
1. Non-overlapping temporal patches ``(batch, channels, n_patches, patch_size)``
   with automatic right-padding so any trial length works seamlessly.
2. 3-layer Temporal Convolutional Patch Tokenizer (GroupNorm + GELU).
3. Channel-aware spatial embeddings + temporal positional embeddings.
4. Pre-norm Transformer Encoder backbone with optional pretrained checkpoint
   loading (``checkpoint_path``) and ``freeze_backbone`` linear-probing mode.
"""

from __future__ import annotations

import os
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from voice.models.base import BaseEEGModel
from voice.models.layers import RevIN


STANDARD_1020_CHANNELS: tuple[str, ...] = (
    "FP1", "FPZ", "FP2", "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ", "AF2", "AF4", "AF6", "AF8", "AF10",
    "F9", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "T10",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10",
    "PO9", "PO7", "PO5", "PO3", "PO1", "POZ", "PO2", "PO4", "PO6", "PO8", "PO10",
    "O1", "OZ", "O2", "IZ", "T3", "T4", "T5", "T6",
)


class TemporalPatchEncoder(nn.Module):
    """LaBraM 3-layer temporal convolutional tokenizer over each EEG patch."""

    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.conv1 = nn.Conv1d(1, embed_dim // 2, kernel_size=7, stride=2, padding=3)
        self.gn1 = nn.GroupNorm(4, embed_dim // 2)
        self.conv2 = nn.Conv1d(embed_dim // 2, embed_dim, kernel_size=3, stride=2, padding=1)
        self.gn2 = nn.GroupNorm(8, embed_dim)
        self.conv3 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1)
        self.gn3 = nn.GroupNorm(8, embed_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        # patches: (batch * channels * n_patches, 1, patch_size)
        h = F.gelu(self.gn1(self.conv1(patches)))
        h = F.gelu(self.gn2(self.conv2(h)))
        h = F.gelu(self.gn3(self.conv3(h)))
        return self.pool(h).squeeze(-1)


class LaBraM(BaseEEGModel):
    """LaBraM neural transformer adapted to the Voice unified contract."""

    def __init__(
        self,
        n_classes: int = 4,
        n_channels: int = 64,
        n_timepoints: int = 256,
        embed_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        patch_size: int | None = None,
        dropout_rate: float = 0.2,
        channel_names: Sequence[str] | None = None,
        checkpoint_path: str | None = None,
        freeze_backbone: bool = False,
        use_revin: bool = False,
    ):
        super().__init__(n_classes=n_classes, n_channels=n_channels, n_timepoints=n_timepoints)
        # Default to 200-sample (1s @ 200Hz) patches when signals are long enough;
        # adapt cleanly for shorter test/window lengths.
        if patch_size is None:
            self.patch_size = 200 if n_timepoints >= 200 else max(16, n_timepoints // 4)
        else:
            self.patch_size = max(8, int(patch_size))
        self.embed_dim = int(embed_dim)
        self.feature_dim = self.embed_dim
        self.revin = RevIN(n_channels) if use_revin else nn.Identity()

        self.patch_encoder = TemporalPatchEncoder(embed_dim=self.embed_dim)

        # Channel lookup vocabulary (10-20 standard + fallback slots)
        vocab_size = max(len(STANDARD_1020_CHANNELS) + 1, n_channels + 1)
        self.spatial_embed = nn.Embedding(vocab_size, self.embed_dim)
        self.register_buffer("channel_indices", self._resolve_channel_indices(n_channels, channel_names))

        max_patches = max(32, (n_timepoints + self.patch_size - 1) // self.patch_size + 2)
        self.temporal_embed = nn.Parameter(torch.randn(1, 1, max_patches, self.embed_dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
        self.embed_drop = nn.Dropout(dropout_rate)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=n_heads,
            dim_feedforward=self.embed_dim * 2,
            dropout=dropout_rate,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.embed_dim, n_classes),
        )

        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load_pretrained(checkpoint_path)
        if freeze_backbone:
            for name, param in self.named_parameters():
                if not name.startswith("classifier"):
                    param.requires_grad = False

    @staticmethod
    def _resolve_channel_indices(n_channels: int, channel_names: Sequence[str] | None) -> torch.Tensor:
        lookup = {ch: idx + 1 for idx, ch in enumerate(STANDARD_1020_CHANNELS)}
        indices = []
        for idx in range(n_channels):
            if channel_names and idx < len(channel_names):
                key = str(channel_names[idx]).strip().upper()
                indices.append(lookup.get(key, (idx % len(STANDARD_1020_CHANNELS)) + 1))
            else:
                indices.append((idx % len(STANDARD_1020_CHANNELS)) + 1)
        return torch.tensor(indices, dtype=torch.long)

    def load_pretrained(self, checkpoint_path: str) -> None:
        """Load compatible weights from a local LaBraM checkpoint file."""
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self.load_state_dict(state, strict=False)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.n_channels:
            raise ValueError(
                f"LaBraM expects (batch, {self.n_channels}, time) EEG tensors, got {tuple(x.shape)}"
            )
        x = self.revin(x)
        batch, channels, time = x.shape
        rem = time % self.patch_size
        if rem != 0:
            x = F.pad(x, (0, self.patch_size - rem))
        n_patches = x.shape[-1] // self.patch_size
        # (B, C, P, patch_size) -> (B*C*P, 1, patch_size)
        patches = x.reshape(batch, channels, n_patches, self.patch_size)
        flat = patches.reshape(batch * channels * n_patches, 1, self.patch_size)
        tokens = self.patch_encoder(flat).reshape(batch, channels, n_patches, self.embed_dim)

        spatial = self.spatial_embed(self.channel_indices).view(1, channels, 1, self.embed_dim)
        temporal = self.temporal_embed[:, :, :n_patches, :]
        tokens = (tokens + spatial + temporal).reshape(batch, channels * n_patches, self.embed_dim)

        cls = self.cls_token.expand(batch, -1, -1)
        seq = self.embed_drop(torch.cat([cls, tokens], dim=1))
        encoded = self.norm(self.transformer(seq))
        return encoded[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
