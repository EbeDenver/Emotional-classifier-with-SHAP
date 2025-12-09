from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from .config import TrainingConfig
from .utils import ensure_dir, get_logger

LOGGER = get_logger(__name__)


def build_pipeline(config: TrainingConfig) -> Pipeline:
    tfidf = TfidfVectorizer(
        max_features=config.max_features,
        ngram_range=config.ngram_range,
        sublinear_tf=True,
        lowercase=True,
        strip_accents="unicode",
    )

    classifier = LogisticRegression(
        penalty=config.penalty,
        C=config.C,
        class_weight=config.class_weight,
        n_jobs=config.n_jobs,
        max_iter=200,
        multi_class="ovr",
        verbose=0,
        random_state=config.random_state,
    )

    return Pipeline([("tfidf", tfidf), ("logreg", classifier)])


def train_pipeline(pipeline: Pipeline, X_train, y_train) -> Pipeline:
    LOGGER.info("Training pipeline on %d samples", len(X_train))
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_pipeline(pipeline: Pipeline, X_test, y_test) -> Dict[str, float | Dict[str, Dict[str, float]]]:
    LOGGER.info("Evaluating pipeline on %d samples", len(X_test))
    y_pred = pipeline.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "micro_f1": f1_score(y_test, y_pred, average="micro"),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }
    return metrics


def persist_pipeline(pipeline: Pipeline, path: Path) -> None:
    ensure_dir(path.parent)
    joblib.dump(pipeline, path)
    LOGGER.info("Saved model to %s", path)


def load_pipeline(path: Path) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {path}")
    LOGGER.info("Loading model from %s", path)
    return joblib.load(path)
