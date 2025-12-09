from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class TrainingConfig:
    """Configuration for training the emotion classifier."""

    dataset_name: str = "go_emotions"
    target_emotions: Optional[List[str]] = field(
        default_factory=lambda: [
            "admiration",
            "amusement",
            "anger",
            "annoyance",
            "approval",
            "caring",
            "confusion",
            "curiosity",
            "desire",
            "disappointment",
            "disapproval",
            "disgust",
            "embarrassment",
            "excitement",
            "fear",
            "gratitude",
            "grief",
            "joy",
            "love",
            "nervousness",
            "optimism",
            "pride",
            "realization",
            "relief",
            "remorse",
            "sadness",
            "surprise",
            "neutral",
        ]
    )
    max_train_samples: int = 12000
    max_eval_samples: int = 2000
    test_size: float = 0.2
    random_state: int = 42
    max_features: int = 20000
    ngram_range: tuple[int, int] = (1, 2)
    penalty: str = "l2"
    C: float = 2.5
    class_weight: Optional[str] = "balanced"
    n_jobs: int = -1
    artifacts_dir: Path = Path("artifacts")
    model_filename: str = "emotion_pipeline.joblib"


@dataclass
class ExplainConfig:
    """Configuration for SHAP explanations."""

    num_background_samples: int = 200
    num_explanations: int = 10
    random_state: int = 42
    output_dir: Path = Path("artifacts") / "explanations"
    summary_plot_name: str = "summary_plot.png"
    bar_plot_name: str = "bar_plot.png"


@dataclass
class ProjectPaths:
    """Utility container for derived paths."""

    config: TrainingConfig

    @property
    def model_path(self) -> Path:
        return self.config.artifacts_dir / self.config.model_filename

    @property
    def metrics_path(self) -> Path:
        return self.config.artifacts_dir / "metrics.json"

    @property
    def label_encoder_path(self) -> Path:
        return self.config.artifacts_dir / "label_encoder.json"
