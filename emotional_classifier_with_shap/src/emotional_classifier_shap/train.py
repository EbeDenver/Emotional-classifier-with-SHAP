from __future__ import annotations

from pathlib import Path
from typing import Dict

from .config import ProjectPaths, TrainingConfig
from .data import build_splits
from .model import build_pipeline, evaluate_pipeline, persist_pipeline, train_pipeline
from .utils import get_logger, save_json, set_global_seed

LOGGER = get_logger(__name__)


def train_model(config: TrainingConfig) -> Dict[str, float]:
    """Train the emotion classifier pipeline and persist artifacts."""

    set_global_seed(config.random_state)
    paths = ProjectPaths(config)

    X_train, X_test, y_train, y_test = build_splits(config)
    pipeline = build_pipeline(config)
    pipeline = train_pipeline(pipeline, X_train, y_train)

    metrics = evaluate_pipeline(pipeline, X_test, y_test)
    persist_pipeline(pipeline, paths.model_path)
    save_json(metrics, paths.metrics_path)

    LOGGER.info("Training complete. Accuracy: %.3f | Macro F1: %.3f", metrics["accuracy"], metrics["macro_f1"])

    return metrics
