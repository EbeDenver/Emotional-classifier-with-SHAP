from __future__ import annotations

from typing import Tuple

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from .config import TrainingConfig
from .utils import get_logger

LOGGER = get_logger(__name__)


def _extract_primary_label(labels: list[int], label_names: list[str], target_emotions: list[str]) -> str | None:
    """Return the first label that belongs to the target emotion set."""

    for label_idx in labels:
        label_name = label_names[label_idx]
        if label_name in target_emotions:
            return label_name
    return None


def load_emotion_dataframe(config: TrainingConfig) -> pd.DataFrame:
    """Load the GoEmotions dataset as a filtered pandas DataFrame."""

    LOGGER.info("Loading %s dataset via 🤗 datasets", config.dataset_name)
    dataset = load_dataset(config.dataset_name, "simplified")
    label_names = dataset["train"].features["labels"].feature.names

    def to_records(split_name: str) -> pd.DataFrame:
        split = dataset[split_name]
        df = split.to_pandas()[["text", "labels"]]
        df["primary_label"] = df["labels"].apply(
            lambda values: _extract_primary_label(values, label_names, config.target_emotions)
        )
        df = df.dropna(subset=["primary_label"]).drop(columns=["labels"]).rename(columns={"primary_label": "label"})
        df["split"] = split_name
        return df

    combined_df = pd.concat([
        to_records("train"),
        to_records("validation"),
        to_records("test"),
    ])

    LOGGER.info("Dataset size after filtering: %d rows", len(combined_df))
    return combined_df.reset_index(drop=True)


def build_splits(config: TrainingConfig) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Return train/test splits ready for model training."""

    df = load_emotion_dataframe(config)

    LOGGER.info("Sampling dataset to %d train / %d eval rows", config.max_train_samples, config.max_eval_samples)

    train_pool = df[df["split"].isin(["train", "validation"])]
    eval_pool = df[df["split"] == "test"]

    train_df = train_pool.sample(
        n=min(config.max_train_samples, len(train_pool)), random_state=config.random_state
    )
    eval_df = eval_pool.sample(
        n=min(config.max_eval_samples, len(eval_pool)), random_state=config.random_state
    )

    combined = pd.concat([train_df, eval_df], ignore_index=True)

    X_train, X_test, y_train, y_test = train_test_split(
        combined["text"],
        combined["label"],
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=combined["label"],
    )

    LOGGER.info(
        "Finished data prep: %d train samples / %d eval samples, %d classes",
        len(X_train),
        len(X_test),
        combined["label"].nunique(),
    )

    return X_train, X_test, y_train, y_test
