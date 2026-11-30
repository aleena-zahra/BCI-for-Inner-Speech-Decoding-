"""Diff-E (Diffusion-based Learning for Imagined Speech EEG) wrapped for Voice BCI.

Based on Kim et al. (2023), "Diff-E: Diffusion-based Learning for Decoding
Imagined Speech EEG" (https://github.com/yorgoon/DiffE).

Combines:
1. A conditional spatial-temporal EEG encoder producing a compact latent vector
   ``z`` (also returned by ``extract_features`` for UMAP/t-SNE auditing).
2. A lightweight DDPM denoising module conditioned on ``z`` and diffusion
   timestep ``t`` to regularize low-SNR covert speech representations.
3. ``compute_loss()`` returning ``CE(logits, y) + diffusion_weight * MSE(eps_hat, eps)``
   during training so ``EEGTrainer`` trains both branches seamlessly.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from voice.models.base import BaseEEGModel
from voice.models.layers import RevIN


class SinusoidalTimestepEmbedding(nn.Module):
    """Standard sinusoidal diffusion timestep embedding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(1, half)
        )
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class ConditionalEEGEncoder(nn.Module):
    """Multi-scale spatial-temporal encoder producing latent representation z."""

    def __init__(self, n_channels: int, d_latent: int = 64, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.AvgPool1d(2),
            nn.Dropout(dropout),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.AvgPool1d(2),
            nn.Dropout(dropout),
            nn.Conv1d(128, d_latent, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(d_latent),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ConditionalDenoiser(nn.Module):
    """Lightweight 1D conditional DDPM noise predictor eps_theta(x_t, t, z)."""

    def __init__(self, n_channels: int, d_latent: int = 64):
        super().__init__()
        self.time_emb = SinusoidalTimestepEmbedding(d_latent)
        self.cond_proj = nn.Linear(d_latent * 2, 64)
        self.in_conv = nn.Conv1d(n_channels, 64, kernel_size=5, padding=2)
        self.mid_block = nn.Sequential(
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.out_conv = nn.Conv1d(64, n_channels, kernel_size=3, padding=1)

    def forward(self, x_noisy: torch.Tensor, timesteps: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        t_feat = self.time_emb(timesteps)
        cond = self.cond_proj(torch.cat([t_feat, z], dim=-1)).unsqueeze(-1)
        h = self.in_conv(x_noisy) + cond
        h = h + self.mid_block(h)
        return self.out_conv(h)


class DiffE(BaseEEGModel):
    """Diff-E imagined-speech classifier with DDPM auxiliary denoising loss."""

    def __init__(
        self,
        n_classes: int = 4,
        n_channels: int = 64,
        n_timepoints: int = 256,
        d_latent: int = 64,
        n_diffusion_steps: int = 100,
        diffusion_weight: float = 0.2,
        dropout_rate: float = 0.25,
        use_revin: bool = False,
    ):
        super().__init__(n_classes=n_classes, n_channels=n_channels, n_timepoints=n_timepoints)
        self.d_latent = int(d_latent)
        self.feature_dim = self.d_latent
        self.n_diffusion_steps = max(10, int(n_diffusion_steps))
        self.diffusion_weight = float(diffusion_weight)
        self.revin = RevIN(n_channels) if use_revin else nn.Identity()

        self.encoder = ConditionalEEGEncoder(n_channels, d_latent=self.d_latent, dropout=dropout_rate)
        self.denoiser = ConditionalDenoiser(n_channels, d_latent=self.d_latent)
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.d_latent),
            nn.Dropout(dropout_rate),
            nn.Linear(self.d_latent, n_classes),
        )

        # Linear beta schedule for DDPM forward process
        betas = torch.linspace(1e-4, 0.02, self.n_diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.n_channels:
            raise ValueError(
                f"DiffE expects (batch, {self.n_channels}, time) EEG tensors, got {tuple(x.shape)}"
            )
        return self.revin(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self._prepare(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))

    def compute_loss(
        self, x: torch.Tensor, y: torch.Tensor, criterion: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_clean = self._prepare(x)
        z = self.encoder(x_clean)
        logits = self.classifier(z)
        cls_loss = criterion(logits, y)

        if self.training and self.diffusion_weight > 0.0:
            batch_size = x_clean.shape[0]
            t = torch.randint(0, self.n_diffusion_steps, (batch_size,), device=x_clean.device)
            noise = torch.randn_like(x_clean)
            a_t = self.sqrt_alphas_cumprod[t].view(batch_size, 1, 1)
            b_t = self.sqrt_one_minus_alphas_cumprod[t].view(batch_size, 1, 1)
            x_noisy = a_t * x_clean + b_t * noise
            pred_noise = self.denoiser(x_noisy, t, z)
            diff_loss = F.mse_loss(pred_noise, noise)
            return cls_loss + self.diffusion_weight * diff_loss, logits

        return cls_loss, logits
