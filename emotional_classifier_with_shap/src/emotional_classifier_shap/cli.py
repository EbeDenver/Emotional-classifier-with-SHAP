from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .config import ExplainConfig, TrainingConfig
from .explain import explain_samples
from .train import train_model

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def train(
    max_train_samples: int = typer.Option(8000, help="Maximum number of training examples."),
    max_eval_samples: int = typer.Option(2000, help="Maximum number of evaluation examples."),
    test_size: float = typer.Option(0.2, help="Fraction to use for hold-out validation."),
    max_features: int = typer.Option(20000, help="TF-IDF max feature count."),
    ngram_max: int = typer.Option(2, help="Maximum n-gram length."),
    c: float = typer.Option(2.5, help="Inverse regularization strength for LogisticRegression."),
) -> None:
    """Train the GoEmotions classifier pipeline."""

    config = TrainingConfig(
        max_train_samples=max_train_samples,
        max_eval_samples=max_eval_samples,
        test_size=test_size,
        max_features=max_features,
        ngram_range=(1, ngram_max),
        C=c,
    )

    metrics = train_model(config)
    typer.echo("Training complete. Macro F1: {:.3f}".format(metrics["macro_f1"]))


@app.command()
def explain(
    background_samples: int = typer.Option(200, help="Number of background documents for SHAP."),
    num_explanations: int = typer.Option(10, help="Number of evaluation documents to explain"),
) -> None:
    """Generate SHAP explanation plots for the trained pipeline."""

    explain_config = ExplainConfig(
        num_background_samples=background_samples,
        num_explanations=num_explanations,
    )
    output_paths = explain_samples(TrainingConfig(), explain_config)
    typer.echo(f"Saved SHAP plots to {output_paths['summary_plot']} and {output_paths['bar_plot']}")


if __name__ == "__main__":
    app()
