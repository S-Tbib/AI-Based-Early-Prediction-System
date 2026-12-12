import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "model"
RANDOM_STATE = 42
MIN_RECALL = 0.80


def make_pipe(clf):
    """Construit un pipeline avec les transformations apprises dans chaque pli."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def get_models():
    """Retourne les modèles candidats dans des pipelines complets."""
    return {
        "Logistic Regression": make_pipe(
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        ),
        "Random Forest": make_pipe(
            RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        ),
        "Gradient Boosting": make_pipe(
            GradientBoostingClassifier(
                n_estimators=100,
                max_depth=2,
                learning_rate=0.05,
                subsample=0.8,
                random_state=RANDOM_STATE,
            )
        ),
        "SVM": make_pipe(
            SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        ),
        "KNN": make_pipe(KNeighborsClassifier(n_neighbors=15)),
        "Naive Bayes": make_pipe(GaussianNB()),
    }


def load_processed_data():
    """Charge les données préparées sans utiliser le test pour la sélection."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    if "Outcome" not in train_df or "Outcome" not in test_df:
        raise ValueError("Les fichiers train.csv et test.csv doivent contenir Outcome.")

    features = [column for column in train_df.columns if column != "Outcome"]
    test_features = [column for column in test_df.columns if column != "Outcome"]
    if set(features) != set(test_features):
        missing = [feature for feature in features if feature not in test_features]
        unexpected = [feature for feature in test_features if feature not in features]
        raise ValueError(
            f"Les features de train.csv et test.csv diffèrent "
            f"(manquantes: {missing}, inattendues: {unexpected})."
        )

    X_train = train_df.loc[:, features]
    y_train = train_df["Outcome"]
    X_test = test_df.loc[:, features]
    y_test = test_df["Outcome"]

    print(f"Données d'entraînement chargées : {X_train.shape}")
    print(f"Données de test chargées : {X_test.shape}")
    return X_train, X_test, y_train, y_test


def compare_models(models, X_train, y_train):
    """Compare les modèles avec une validation croisée répétée sur le train."""
    cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=RANDOM_STATE,
    )
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    rows = []
    model_names = []
    for model_name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            scoring=scoring,
            cv=cv,
            return_train_score=True,
            n_jobs=-1,
        )
        model_names.append(model_name)
        rows.append({
            "CV ROC-AUC": scores["test_roc_auc"].mean(),
            "± std": scores["test_roc_auc"].std(),
            "CV F1": scores["test_f1"].mean(),
            "CV Recall": scores["test_recall"].mean(),
            "CV Precision": scores["test_precision"].mean(),
            "CV Accuracy": scores["test_accuracy"].mean(),
            "Gap AUC (train-CV)": (
                scores["train_roc_auc"].mean() - scores["test_roc_auc"].mean()
            ),
        })

    comparison = pd.DataFrame(rows, index=model_names).sort_values(
        "CV ROC-AUC",
        ascending=False,
    )
    print(comparison.to_string())
    return comparison


def tune_best_model(models, comparison, X_train, y_train):
    """Régle le meilleur modèle avec une validation croisée sur le train."""
    best_name = comparison.index[0]
    param_grids = {
        "Random Forest": {
            "clf__max_depth": [3, 5, 8, None],
            "clf__min_samples_leaf": [1, 3, 5, 10],
            "clf__n_estimators": [200, 400],
        },
        "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10]},
        "SVM": {
            "clf__C": [0.1, 1, 10],
            "clf__gamma": ["scale", 0.01, 0.1],
        },
        "Gradient Boosting": {
            "clf__max_depth": [2, 3],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__n_estimators": [100, 200],
        },
        "KNN": {"clf__n_neighbors": [5, 9, 15, 25]},
        "Naive Bayes": {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]},
    }
    tuning_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    search = GridSearchCV(
        estimator=models[best_name],
        param_grid=param_grids[best_name],
        scoring="roc_auc",
        cv=tuning_cv,
        refit=True,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    print(f"Meilleur modèle : {best_name}")
    print(f"Meilleurs paramètres : {search.best_params_}")
    print(f"Score CV ROC-AUC : {search.best_score_:.4f}")
    print("Ce score est légèrement optimiste car il utilise la sélection des hyperparamètres sur le train.")
    return best_name, search


def select_threshold(model, X_train, y_train, cv):
    """Choisit le seuil maximisant la précision sous la contrainte de rappel."""
    oof_proba = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
    eligible = np.flatnonzero(recall[:-1] >= MIN_RECALL)

    if eligible.size:
        best_index = eligible[np.argmax(precision[:-1][eligible])]
        threshold = float(thresholds[best_index])
    else:
        threshold = 0.5

    print(f"Seuil de décision sélectionné sur le train : {threshold:.4f}")
    return threshold


def save_artifacts(best_name, search, threshold, features, comparison):
    """Sauvegarde le pipeline complet et ses métadonnées."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_DIR / "model.pkl")

    metadata = {
        "model_name": best_name,
        "best_params": search.best_params_,
        "threshold": threshold,
        "features": features,
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
    }
    with (MODEL_DIR / "model_meta.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    comparison.to_csv(MODEL_DIR / "model_performance.csv", index=False)
    print("Artefacts sauvegardés : model.pkl, model_meta.json, model_performance.csv")


def train_pipeline():
    """Entraîne, règle et évalue le modèle sans fuite de données."""
    X_train, X_test, y_train, y_test = load_processed_data()
    models = get_models()
    comparison = compare_models(models, X_train, y_train)
    best_name, search = tune_best_model(models, comparison, X_train, y_train)

    tuning_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    threshold = select_threshold(search.best_estimator_, X_train, y_train, tuning_cv)

    y_proba = search.best_estimator_.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    print("Rapport de classification sur le test :")
    print(classification_report(y_test, y_pred, target_names=["Non diabétique", "Diabétique"]))
    print(f"ROC-AUC sur le test : {roc_auc_score(y_test, y_proba):.4f}")
    print("Ne pas utiliser ces résultats pour re-choisir le modèle.")

    save_artifacts(
        best_name,
        search,
        threshold,
        list(X_train.columns),
        comparison,
    )


if __name__ == "__main__":
    train_pipeline()
