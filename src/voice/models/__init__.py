"""Models subpackage for Voice BCI Inner Speech Decoding."""

from voice.models.base import (
    BaseEEGModel,
    MODEL_REGISTRY,
    build_deep_model,
    get_model_spec,
    list_deep_models,
    register_model,
)
from voice.models.svm import CSPSVMClassifier

__all__ = [
    "BaseEEGModel",
    "CSPSVMClassifier",
    "DiffE",
    "EEGNet",
    "EEGConformer",
    "EEGMamba",
    "FBCNet",
    "LaBraM",
    "MODEL_REGISTRY",
    "RevIN",
    "build_deep_model",
    "get_model_spec",
    "list_deep_models",
    "register_model",
]


def __getattr__(name: str):
    if name == "EEGNet":
        from voice.models.eegnet import EEGNet

        return EEGNet
    if name == "EEGConformer":
        from voice.models.eegconformer import EEGConformer

        return EEGConformer
    if name == "FBCNet":
        from voice.models.fbcnet import FBCNet

        return FBCNet
    if name == "DiffE":
        from voice.models.diffe import DiffE

        return DiffE
    if name == "LaBraM":
        from voice.models.labram import LaBraM

        return LaBraM
    if name == "EEGMamba":
        from voice.models.eegmamba import EEGMamba

        return EEGMamba
    if name == "RevIN":
        from voice.models.layers import RevIN

        return RevIN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
