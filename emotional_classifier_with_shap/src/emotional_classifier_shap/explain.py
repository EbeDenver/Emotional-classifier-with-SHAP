from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import shap
from matplotlib import pyplot as plt

from .config import ExplainConfig, ProjectPaths, TrainingConfig
from .data import build_splits
from .model import load_pipeline
from .utils import ensure_dir, get_logger, set_global_seed

LOGGER = get_logger(__name__)


def _sample_series(series, n: int, seed: int):
    n = min(n, len(series))
    return series.sample(n=n, random_state=seed, replace=False)


def explain_samples(
    train_config: TrainingConfig,
    explain_config: ExplainConfig,
) -> Dict[str, Path]:
    """Generate SHAP explanations and persist summary plots."""

    set_global_seed(explain_config.random_state)
    paths = ProjectPaths(train_config)
    pipeline = load_pipeline(paths.model_path)

    X_train, X_test, _, _ = build_splits(train_config)

    background_texts = _sample_series(X_train, explain_config.num_background_samples, explain_config.random_state)
    explain_texts = _sample_series(X_test, explain_config.num_explanations, explain_config.random_state)

    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["logreg"]

    background_matrix = vectorizer.transform(background_texts)
    explain_matrix = vectorizer.transform(explain_texts)

    explainer = shap.LinearExplainer(classifier, background_matrix, feature_perturbation="interventional")
    shap_values = explainer(explain_matrix)

    ensure_dir(explain_config.output_dir)

    summary_path = explain_config.output_dir / explain_config.summary_plot_name
    bar_path = explain_config.output_dir / explain_config.bar_plot_name

    LOGGER.info("Saving SHAP summary plot to %s", summary_path)
    plt.figure()
    shap.summary_plot(shap_values, features=explain_matrix, feature_names=vectorizer.get_feature_names_out(), show=False)
    plt.tight_layout()
    plt.savefig(summary_path, dpi=200)
    plt.close()

    LOGGER.info("Saving SHAP bar plot to %s", bar_path)
    plt.figure()
    shap.summary_plot(
        shap_values,
        features=explain_matrix,
        feature_names=vectorizer.get_feature_names_out(),
        show=False,
        plot_type="bar",
    )
    plt.tight_layout()
    plt.savefig(bar_path, dpi=200)
    plt.close()

    return {
        "summary_plot": summary_path,
        "bar_plot": bar_path,
    }
