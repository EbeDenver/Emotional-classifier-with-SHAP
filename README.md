# Emotional classifier with SHAP

End-to-end reference project for training a text emotion classifier on the moderately complex **GoEmotions** dataset and interpreting its predictions with **SHAP**. The implementation relies on a TF-IDF + Logistic Regression pipeline, making it fast to train while still benefiting from high-quality explanations.

## Project layout

```
emotional_classifier_with_shap/
│  pyproject.toml
│  requirements.txt
└─ src/
   └─ emotional_classifier_shap/
      ├─ config.py                # Dataclasses holding training/explain configs
      ├─ data.py                  # GoEmotions ingestion + preprocessing helpers
      ├─ model.py                 # Pipeline build/train/eval utilities
      ├─ train.py                 # Orchestrates training loop + artifact saving
      ├─ explain.py               # Generates SHAP explanations & plots
      ├─ cli.py                   # Typer-powered CLI (train/explain commands)
      └─ utils.py                 # Logging, seeding, serialization helpers
```

Artifacts such as the trained pipeline, metrics, and SHAP plots will be saved under `artifacts/` the first time you run the commands below.

## Getting started

1. **Install dependencies** (Python 3.10+ recommended):
   ```bash
   cd emotional_classifier_with_shap
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Train the classifier** (downloads the GoEmotions dataset automatically):
   ```bash
   python -m emotional_classifier_shap.cli train \
     --max-train-samples 8000 \
     --max-eval-samples 2000 \
     --test-size 0.2 \
     --max-features 20000 \
     --ngram-max 2 \
     --c 2.5
   ```
   - Produces `artifacts/emotion_pipeline.joblib` and `artifacts/metrics.json` with accuracy and F1 metrics.

3. **Generate SHAP explanations** for a random subset of samples:
   ```bash
   python -m emotional_classifier_shap.cli explain \
     --background-samples 200 \
     --num-explanations 10
   ```
   - Saves plots to `artifacts/explanations/summary_plot.png` and `bar_plot.png` highlighting the tokens driving each emotion prediction.

## Notes on the dataset

- Uses the [GoEmotions](https://huggingface.co/datasets/go_emotions) corpus (58k Reddit comments, 28 emotion labels), which offers a moderate level of complexity for multi-class emotion recognition.
- We keep only the first valid emotion label per example to reduce the problem to single-label classification, but the preprocessing pipeline can be extended to multi-label setups if needed.

## Next steps

- Swap in transformer encoders (e.g., DistilBERT) for higher accuracy.
- Persist SHAP values per sample to drive interactive dashboards.
- Extend the data module to support class-balanced sampling or curriculum learning strategies.
