"""
Prediction module for new data
"""

import json
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "model"

DEFAULT_FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


class DiabetesPredictor:
    def __init__(self):
        self.model = None
        self.threshold = 0.5
        self.metadata = {}
        self.feature_names = DEFAULT_FEATURE_NAMES.copy()
        self._shap_explainer = None
        self._shap_transformer = None
        self._explanation_scale = None
        
    def load_model(self):
        model_path = MODEL_DIR / "model.pkl"
        metadata_path = MODEL_DIR / "model_meta.json"

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        model = joblib.load(model_path)
        features = metadata.get("features", DEFAULT_FEATURE_NAMES)
        if not isinstance(features, list) or not features:
            raise ValueError("Les métadonnées du modèle doivent définir ses features.")
        if not hasattr(model, "predict_proba"):
            raise ValueError("Le modèle chargé ne fournit pas predict_proba().")

        threshold = float(metadata["threshold"])
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Le seuil du modèle doit être compris entre 0 et 1.")

        self.model = model
        self.metadata = metadata
        self.feature_names = features
        self.threshold = threshold
        self._shap_explainer = None
        self._shap_transformer = None
        self._explanation_scale = None
        print("Model loaded")

    # INTERPRETATION
    def interpret_result(self, prediction, probability):
        if probability >= 0.7:
            return "High"
        elif probability >= 0.4:
            return "Medium"
        else:
            return "Low"

    # PREPROCESSING
    def preprocess_input(self, input_data):
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = pd.DataFrame(input_data).copy()

        missing = [feature for feature in self.feature_names if feature not in df.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        if df.empty:
            raise ValueError("At least one patient row is required.")

        df = df.loc[:, self.feature_names].copy()
        for feature in self.feature_names:
            df[feature] = pd.to_numeric(df[feature], errors="raise")
        for column in ZERO_AS_MISSING:
            if column in df.columns:
                df[column] = df[column].replace(0, np.nan)
        if df[self.feature_names].isna().to_numpy().all():
            raise ValueError("At least one patient feature must have a known value.")

        return df

    def _positive_class_probabilities(self, features):
        if self.model is None:
            raise ValueError("Model not loaded.")

        classes = np.asarray(getattr(self.model, "classes_", [0, 1]))
        positive_indices = np.flatnonzero(classes == 1)
        if positive_indices.size != 1:
            raise ValueError("The model must expose a positive class equal to 1.")
        return self.model.predict_proba(features)[:, positive_indices[0]]

    # SINGLE PREDICTION
    def predict(self, input_data):

        X = self.preprocess_input(input_data)
        if len(X) != 1:
            raise ValueError("predict() accepts exactly one patient; use predict_batch().")

        probability = float(self._positive_class_probabilities(X)[0])

        prediction = int(probability >= self.threshold)

        return prediction, probability

    
    # BATCH PREDICTION
    def predict_batch(self, input_data):

        X = self.preprocess_input(input_data)

        probabilities = self._positive_class_probabilities(X)

        predictions = (probabilities >= self.threshold).astype(int)

        return predictions, probabilities

    def _build_shap_explainer(self):
        import shap
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        train_path = BASE_DIR / "data" / "processed" / "train.csv"
        train_df = pd.read_csv(train_path)
        missing = [feature for feature in self.feature_names if feature not in train_df]
        if missing:
            raise ValueError(f"Training data is missing features: {missing}")

        background = self.preprocess_input(train_df.loc[:, self.feature_names])
        background = background.sample(n=min(100, len(background)), random_state=42)

        if (
            isinstance(self.model, Pipeline)
            and isinstance(self.model.steps[-1][1], LogisticRegression)
        ):
            self._shap_transformer = self.model[:-1]
            background = self._shap_transformer.transform(background)
            self._shap_explainer = shap.Explainer(
                self.model.steps[-1][1],
                background,
                algorithm="linear",
            )
            self._explanation_scale = "log-odds"
        else:
            self._shap_explainer = shap.Explainer(
                self._positive_class_probabilities,
                background,
                algorithm="permutation",
                seed=int(self.metadata.get("random_state", 42)),
            )
            self._explanation_scale = "probability"

    def explain(self, input_data, top_k=5):
        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        patient = self.preprocess_input(input_data)
        if len(patient) != 1:
            raise ValueError("explain() accepts exactly one patient.")
        if self._shap_explainer is None:
            self._build_shap_explainer()

        explanation_input = patient
        if self._shap_transformer is not None:
            explanation_input = self._shap_transformer.transform(patient)
            explanation = self._shap_explainer(explanation_input)
        else:
            explanation = self._shap_explainer(
                explanation_input,
                max_evals=2 * len(self.feature_names) + 1,
            )

        values = np.asarray(explanation.values)
        if values.ndim == 3:
            classes = np.asarray(getattr(self.model, "classes_", [0, 1]))
            positive_index = int(np.flatnonzero(classes == 1)[0])
            values = values[:, :, positive_index]
        if values.shape != (1, len(self.feature_names)):
            raise RuntimeError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

        contributions = values[0]
        order = np.argsort(np.abs(contributions))[::-1][:top_k]
        factors = []
        for index in order:
            value = patient.iloc[0][self.feature_names[index]]
            factors.append({
                "feature": self.feature_names[index],
                "value": None if pd.isna(value) else float(value),
                "impact": float(contributions[index]),
            })

        return {
            "probability": float(self._positive_class_probabilities(patient)[0]),
            "threshold": self.threshold,
            "scale": self._explanation_scale,
            "baseline_score": float(np.asarray(explanation.base_values).reshape(-1)[0]),
            "factors": factors,
        }

    # MODEL INFORMATION
    def get_model_info(self):
        """Get algorithm name and accuracy"""
        if self.model is None:
            raise ValueError("Model not loaded.")
        
        return {
            "algorithm": self.metadata["model_name"],
            "accuracy": self.metadata.get("test_metrics", {}).get("accuracy"),
            "version": "1.0.0",
            "last_prediction": None
        }


# =========================
# EXAMPLE USAGE
# =========================
def predict_single_patient():

    print("=" * 60)
    print("PREDICTION FOR NEW PATIENT")
    print("=" * 60)

    predictor = DiabetesPredictor()

    predictor.load_model()

    patient_data = {
        'Pregnancies': 2,
        'Glucose': 140,
        'BloodPressure': 80,
        'SkinThickness': 25,
        'Insulin': 100,
        'BMI': 32.5,
        'DiabetesPedigreeFunction': 0.5,
        'Age': 35
    }

    print("\nPatient data:")
    for k, v in patient_data.items():
        print(f"  {k}: {v}")

    prediction, probability = predictor.predict(patient_data)

    interpretation = predictor.interpret_result(prediction, probability)

    print("\n" + "=" * 60)
    print("\nRESULT")
    print("=" * 60)

    print(f"Prediction: {'DIABETIC' if prediction == 1 else 'NON-DIABETIC'}")
    print(f"Probability: {probability:.2%}")
    print(f"Interpretation: {interpretation}")
    print("=" * 60)

    return prediction, probability

# RUN
if __name__ == "__main__":
    predict_single_patient()