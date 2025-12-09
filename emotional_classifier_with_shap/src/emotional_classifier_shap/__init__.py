"""Emotional classifier with SHAP explanations."""

from .config import TrainingConfig, ExplainConfig
from .train import train_model
from .explain import explain_samples

__all__ = [
    "TrainingConfig",
    "ExplainConfig",
    "train_model",
    "explain_samples",
]
