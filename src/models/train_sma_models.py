
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"
MODEL_DIR = BASE_DIR / "model" / "sma"

sys.path.insert(0, str(SRC_DIR))

from models.tirth_train import (
    get_models,
    load_processed_data,
    select_threshold,
    RANDOM_STATE,
)

# Models selected for the multi-agent system
SMA_MODELS = [
    "Random Forest",
    "SVM",
    "Gradient Boosting",
]


def train_sma_models():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing train/test split
    X_train, X_test, y_train, y_test = load_processed_data()

    models = get_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []

    for model_name in SMA_MODELS:
        print("\n" + "=" * 60)
        print(f"Training: {model_name}")
        print("=" * 60)

        model = models[model_name]

        # Select threshold using out-of-fold predictions on train only
        threshold = select_threshold(
            model,
            X_train,
            y_train,
            cv,
        )

        # Train the complete pipeline on training data
        model.fit(X_train, y_train)

        # Evaluate on the untouched test set
        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        metrics = {
            "model": model_name,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(
                precision_score(y_test, predictions, zero_division=0)
            ),
            "recall": float(
                recall_score(y_test, predictions, zero_division=0)
            ),
            "f1_score": float(
                f1_score(y_test, predictions, zero_division=0)
            ),
            "roc_auc": float(
                roc_auc_score(y_test, probabilities)
            ),
        }

        # Generate filename
        filename = model_name.lower().replace(" ", "_")
        model_path = MODEL_DIR / f"{filename}.pkl"
        metadata_path = MODEL_DIR / f"{filename}_meta.json"

        # Save fitted pipeline
        joblib.dump(model, model_path)

        metadata = {
            "model_name": model_name,
            "threshold": float(threshold),
            "features": list(X_train.columns),
            "sklearn_version": sklearn.__version__,
            "random_state": RANDOM_STATE,
            "threshold_strategy": (
                "Out-of-fold precision maximization "
                "subject to recall >= 0.80"
            ),
            "test_metrics": metrics,
        }

        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4, ensure_ascii=False)

        results.append(metrics)

        print(f"Model saved: {model_path}")
        print(f"Threshold: {threshold:.4f}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-score: {metrics['f1_score']:.4f}")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")

    # Save comparison
    results_df = pd.DataFrame(results)
    results_df.to_csv(
        MODEL_DIR / "sma_model_performance.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("MULTI-AGENT MODELS TRAINING COMPLETED")
    print("=" * 60)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    train_sma_models()
