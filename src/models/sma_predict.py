
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "model" / "sma"


MODEL_CONFIG = {
    "random_forest": "Random Forest",
    "svm": "SVM",
    "gradient_boosting": "Gradient Boosting",
}


class SMAPredictor:

    def __init__(self):
        self.models = {}

        self.zero_columns = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
        ]

    def load_models(self):
        loaded_models = {}
        for key, model_name in MODEL_CONFIG.items():
            model_path = MODEL_DIR / f"{key}.pkl"
            metadata_path = MODEL_DIR / f"{key}_meta.json"

            if not model_path.exists():
                raise FileNotFoundError(model_path)

            if not metadata_path.exists():
                raise FileNotFoundError(metadata_path)

            try:
                model = joblib.load(model_path)
            except ValueError as error:
                raise ValueError(
                    f"Cannot deserialize {model_name} from {model_path}. "
                    "Check NumPy/scikit-learn compatibility and regenerate "
                    "the SMA artifacts with src/models/train_sma_models.py."
                ) from error

            with metadata_path.open(
                "r", encoding="utf-8"
            ) as file:
                metadata = json.load(file)

            features = metadata.get("features")
            if not isinstance(features, list) or not features:
                raise ValueError(
                    f"{model_name} metadata must define its feature order"
                )
            threshold = float(metadata["threshold"])
            if not np.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError(
                    f"{model_name} threshold must be between 0 and 1"
                )
            if not hasattr(model, "predict_proba"):
                raise ValueError(
                    f"{model_name} does not support predict_proba"
                )

            loaded_models[key] = {
                "model": model,
                "metadata": metadata,
            }

            print(f"[SMA] {model_name} loaded successfully")

        self.models = loaded_models

    def predict(self, model_key, patient_data):

        if model_key not in self.models:
            raise KeyError(f"Unknown model: {model_key}")

        model_info = self.models[model_key]

        model = model_info["model"]
        metadata = model_info["metadata"]

        features = metadata["features"]
        threshold = float(metadata["threshold"])

        if isinstance(patient_data, dict):
            df = pd.DataFrame([patient_data])
        else:
            df = pd.DataFrame(patient_data).copy()

        missing = [
            feature for feature in features
            if feature not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )

        df = df[features].copy()
        if len(df) != 1:
            raise ValueError("predict() accepts exactly one patient.")
        for feature in features:
            df[feature] = pd.to_numeric(df[feature], errors="raise")

        for column in self.zero_columns:
            if column in df.columns:
                df[column] = df[column].replace(0, np.nan)

        classes = np.asarray(getattr(model, "classes_", [0, 1]))
        positive_indices = np.flatnonzero(classes == 1)
        if positive_indices.size != 1:
            raise ValueError(
                f"{metadata['model_name']} must expose a positive class equal to 1"
            )
        probability = float(
            model.predict_proba(df)[0][positive_indices[0]]
        )

        prediction = int(probability >= threshold)

        if probability >= 0.7:
            score_band = "High"
        elif probability >= 0.4:
            score_band = "Medium"
        else:
            score_band = "Low"

        return {
            "model_key": model_key,
            "model_name": metadata["model_name"],
            "prediction": prediction,
            "label": (
                "Diabetic" if prediction == 1
                else "Non-Diabetic"
            ),
            "probability": round(probability, 6),
            "threshold": threshold,
            "score_band": score_band,
        }
