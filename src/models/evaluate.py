"""Evaluate the trained pipeline using the notebook's test-set protocol."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "model"
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = MODEL_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_metadata():
    with (MODEL_DIR / "model_meta.json").open("r", encoding="utf-8") as file:
        return json.load(file)


def load_model_and_data(metadata=None):
    metadata = metadata or load_metadata()
    model = joblib.load(MODEL_DIR / "model.pkl")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    features = metadata["features"]

    missing_features = [feature for feature in features if feature not in test_df]
    if missing_features:
        raise ValueError(f"Colonnes manquantes dans test.csv : {missing_features}")
    if "Outcome" not in test_df:
        raise ValueError("La colonne cible 'Outcome' est absente de test.csv.")

    X_test = test_df.loc[:, features]
    y_test = test_df["Outcome"]
    print("Model loaded")
    print(f"Test samples: {X_test.shape[0]}")
    return model, X_test, y_test


def positive_class_probabilities(model, X):
    if not hasattr(model, "predict_proba"):
        raise ValueError("Le modèle chargé ne fournit pas predict_proba().")

    classes = np.asarray(getattr(model, "classes_", [0, 1]))
    positive_indices = np.flatnonzero(classes == 1)
    if positive_indices.size != 1:
        raise ValueError("Le modèle doit fournir une classe positive égale à 1.")

    return model.predict_proba(X)[:, positive_indices[0]]


def bootstrap_ci(y_true, y_proba, y_pred, n_bootstrap=2000, seed=42):
    """Return 95% bootstrap confidence intervals for notebook metrics."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = np.asarray(y_pred)
    if not (len(y_true) == len(y_proba) == len(y_pred)) or not len(y_true):
        raise ValueError("Les tableaux d'évaluation doivent avoir la même taille non nulle.")

    rng = np.random.default_rng(seed)
    metric_values = {
        "Accuracy": [],
        "Precision": [],
        "Recall": [],
        "F1": [],
        "ROC-AUC": [],
    }

    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(y_true), len(y_true))
        y_true_sample = y_true[indices]
        if np.unique(y_true_sample).size < 2:
            continue

        y_pred_sample = y_pred[indices]
        y_proba_sample = y_proba[indices]
        metric_values["Accuracy"].append(
            accuracy_score(y_true_sample, y_pred_sample)
        )
        metric_values["Precision"].append(
            precision_score(y_true_sample, y_pred_sample, zero_division=0)
        )
        metric_values["Recall"].append(
            recall_score(y_true_sample, y_pred_sample, zero_division=0)
        )
        metric_values["F1"].append(
            f1_score(y_true_sample, y_pred_sample, zero_division=0)
        )
        metric_values["ROC-AUC"].append(
            roc_auc_score(y_true_sample, y_proba_sample)
        )

    intervals = {}
    for name, values in metric_values.items():
        if not values:
            raise ValueError("Impossible de calculer les intervalles bootstrap.")
        lower, upper = np.percentile(values, [2.5, 97.5])
        intervals[name] = (float(lower), float(upper))
    return intervals


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non diab.", "Diab."],
        yticklabels=["Non diab.", "Diab."],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    path = REPORT_DIR / "confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")


def plot_roc(y_true, y_proba):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.title("ROC Curve")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    path = REPORT_DIR / "roc_curve.png"
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")
    return roc_auc


def plot_pr(y_true, y_proba):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"Average precision = {pr_auc:.3f}")
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    path = REPORT_DIR / "pr_curve.png"
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")
    return pr_auc


def plot_evaluation_overview(y_true, y_pred, y_proba, roc_auc):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    sns.heatmap(
        confusion_matrix(y_true, y_pred),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non diab.", "Diab."],
        yticklabels=["Non diab.", "Diab."],
        ax=axes[0],
    )
    axes[0].set_title("Matrice de confusion")
    axes[0].set_xlabel("Prédit")
    axes[0].set_ylabel("Réel")

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    axes[1].plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].set_title("Courbe ROC")
    axes[1].set_xlabel("Taux de faux positifs")
    axes[1].set_ylabel("Taux de vrais positifs")
    axes[1].legend()

    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    prevalence = np.mean(y_true)
    axes[2].plot(recall, precision)
    axes[2].axhline(
        prevalence,
        linestyle="--",
        color="gray",
        label=f"Hasard = {prevalence:.4f}",
    )
    axes[2].set_title("Courbe Précision-Rappel")
    axes[2].set_xlabel("Rappel")
    axes[2].set_ylabel("Précision")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(REPORT_DIR / "evaluation_overview.png", dpi=200)
    plt.close(fig)


def evaluate():
    metadata = load_metadata()
    model, X_test, y_test = load_model_and_data(metadata)
    y_proba = positive_class_probabilities(model, X_test)
    threshold = float(metadata["threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Le seuil du modèle doit être compris entre 0 et 1.")

    y_true = y_test.to_numpy()
    y_pred = (y_proba >= threshold).astype(int)
    ci = bootstrap_ci(y_true, y_proba, y_pred)
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
        "PR-AUC": average_precision_score(y_true, y_proba),
    }

    for name in ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC"):
        lower, upper = ci[name]
        print(f"{name} : {metrics[name]:.4f} (IC 95 % : [{lower:.4f}, {upper:.4f}])")
    print(f"PR-AUC (average precision) : {metrics['PR-AUC']:.4f}")
    print("\nRapport de classification :")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["Non diab.", "Diab."],
        zero_division=0,
    ))

    plot_confusion_matrix(y_true, y_pred)
    plot_roc(y_true, y_proba)
    plot_pr(y_true, y_proba)
    plot_evaluation_overview(y_true, y_pred, y_proba, metrics["ROC-AUC"])
    print("\nEvaluation completed")
    return {"metrics": metrics, "confidence_intervals": ci}


if __name__ == "__main__":
    evaluate()
