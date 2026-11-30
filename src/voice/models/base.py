"""Unified base wrapper and registry for all Voice PyTorch deep EEG models.

Every built-in or external SOTA model (EEGNet, EEGConformer, FBCNet, Diff-E,
LaBraM, EEGMamba, etc.) plugs into EEGTrainer, LatentSpaceAuditor,
SafetyCalibrator, and the Streamlit UI through this single contract:

- Input tensor shape: ``(batch, channels, time)``
- ``extract_features(x)`` -> ``(batch, feature_dim)`` penultimate embeddings
- ``forward(x)`` -> ``(batch, n_classes)`` raw class logits
- ``compute_loss(x, y, criterion)`` -> ``(loss, logits)`` (override for
  auxiliary losses such as Diff-E's diffusion objective)
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Callable

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - allows importing registry metadata without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


if nn is not None:
    class BaseEEGModel(nn.Module):
        """Standard interface for all PyTorch EEG classifiers in Voice."""

        def __init__(self, n_classes: int, n_channels: int, n_timepoints: int):
            super().__init__()
            if min(n_classes, n_channels, n_timepoints) < 1:
                raise ValueError("Class, channel, and time dimensions must be positive")
            self.n_classes = int(n_classes)
            self.n_channels = int(n_channels)
            self.n_timepoints = int(n_timepoints)

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            """Return penultimate latent representation ``(batch, feature_dim)``."""
            raise NotImplementedError

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Return unnormalized class logits ``(batch, n_classes)``."""
            raise NotImplementedError

        def compute_loss(
            self, x: torch.Tensor, y: torch.Tensor, criterion: nn.Module
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Compute training/validation loss and logits.

            Override in models with auxiliary losses (e.g., Diff-E).
            """
            logits = self.forward(x)
            return criterion(logits, y), logits
else:
    class BaseEEGModel:  # type: ignore[no-redef]
        """Placeholder when PyTorch is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "Deep models require PyTorch. Install with: pip install -e '.[deep-learning]'"
            )


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and lazy builder for one registered deep EEG architecture."""

    name: str
    builder: Callable[..., Any]
    description: str = ""
    supports_attention: bool = False


MODEL_REGISTRY: dict[str, ModelSpec] = {}


def register_model(
    name: str,
    builder: Callable[..., Any],
    *,
    description: str = "",
    supports_attention: bool = False,
) -> None:
    """Register a deep EEG model builder under a display name."""
    MODEL_REGISTRY[name] = ModelSpec(
        name=name,
        builder=builder,
        description=description,
        supports_attention=supports_attention,
    )


def _build_eegnet(**kwargs):
    from voice.models.eegnet import EEGNet

    return _call_filtered(EEGNet, kwargs)


def _build_eegconformer(**kwargs):
    from voice.models.eegconformer import EEGConformer

    return _call_filtered(EEGConformer, kwargs)


def _build_fbcnet(**kwargs):
    from voice.models.fbcnet import FBCNet

    return _call_filtered(FBCNet, kwargs)


def _build_diffe(**kwargs):
    from voice.models.diffe import DiffE

    return _call_filtered(DiffE, kwargs)


def _build_labram(**kwargs):
    from voice.models.labram import LaBraM

    return _call_filtered(LaBraM, kwargs)


def _build_eegmamba(**kwargs):
    from voice.models.eegmamba import EEGMamba

    return _call_filtered(EEGMamba, kwargs)


def _call_filtered(factory: Callable[..., Any], kwargs: dict[str, Any]):
    """Pass only keyword arguments accepted by ``factory``."""
    sig = inspect.signature(factory)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return factory(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters and v is not None}
    return factory(**filtered)


def _ensure_builtin_models() -> None:
    if "EEGNet" not in MODEL_REGISTRY:
        register_model(
            "EEGNet",
            _build_eegnet,
            description="Compact temporal + depthwise-spatial CNN baseline",
        )
    if "EEGConformer" not in MODEL_REGISTRY:
        register_model(
            "EEGConformer",
            _build_eegconformer,
            description="Convolutional patch encoder with Transformer self-attention",
            supports_attention=True,
        )
    if "FBCNet" not in MODEL_REGISTRY:
        register_model(
            "FBCNet",
            _build_fbcnet,
            description="Filter-Bank Convolutional Network (multi-band log-variance)",
        )
    if "DiffE" not in MODEL_REGISTRY:
        register_model(
            "DiffE",
            _build_diffe,
            description="Diffusion-based imagined speech EEG decoder (DDPM + encoder)",
        )
    if "LaBraM" not in MODEL_REGISTRY:
        register_model(
            "LaBraM",
            _build_labram,
            description="Large Brain Model foundation transformer with temporal patching",
        )
    if "EEGMamba" not in MODEL_REGISTRY:
        register_model(
            "EEGMamba",
            _build_eegmamba,
            description="Criss-cross spatial-temporal frequency-patch Mamba foundation model",
        )


def list_deep_models() -> list[str]:
    """Return all registered deep model names in display order."""
    _ensure_builtin_models()
    return list(MODEL_REGISTRY.keys())


def get_model_spec(name: str) -> ModelSpec:
    """Look up a registered model specification by name."""
    _ensure_builtin_models()
    if name not in MODEL_REGISTRY:
        supported = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unsupported deep model: {name}. Available: {supported}")
    return MODEL_REGISTRY[name]


def build_deep_model(
    name: str,
    *,
    n_classes: int,
    n_channels: int,
    n_timepoints: int,
    sfreq: float = 250.0,
    channel_names: list[str] | tuple[str, ...] | None = None,
    **kwargs: Any,
):
    """Instantiate any registered deep EEG model using the unified contract."""
    spec = get_model_spec(name)
    all_kwargs = {
        "n_classes": n_classes,
        "n_channels": n_channels,
        "n_timepoints": n_timepoints,
        "sfreq": sfreq,
        "channel_names": channel_names,
        **kwargs,
    }
    return spec.builder(**all_kwargs)
