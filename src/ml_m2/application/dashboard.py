from __future__ import annotations

from typing import Any

import pandas as pd

from ml_m2.infrastructure.artifacts import (
    load_fruits_payload,
    list_artifact_status,
    load_pokemon_payload,
    load_sonar_payload,
)
from ml_m2.fruits import explain_cluster_with_shap


def predict_pokemon_win_rate(sample: pd.DataFrame) -> float:
    payload = load_pokemon_payload()
    model = payload["model"]
    return float(model.predict(sample)[0])


def predict_sonar_label(sample: pd.DataFrame) -> str:
    payload = load_sonar_payload()
    model = payload["model"]
    return str(model.predict(sample)[0])


def predict_sonar_cluster(sample: pd.DataFrame) -> int:
    """Compatibility alias for historical unsupervised API."""
    return 1 if predict_sonar_label(sample) == "M" else 0


def predict_fruits_cluster(sample: pd.DataFrame) -> int:
    payload = load_fruits_payload()
    model = payload["model"]
    return int(model.predict(sample)[0])


def explain_fruits_cluster(sample: pd.DataFrame, background_size: int = 50, nsamples: int = 100) -> dict[str, Any]:
    return explain_cluster_with_shap(sample, background_size=background_size, nsamples=nsamples)


def get_pokemon_feature_columns() -> list[str]:
    payload = load_pokemon_payload()
    return list(payload["feature_columns"])


def get_pokemon_metrics() -> dict[str, Any]:
    payload = load_pokemon_payload()
    return dict(payload["metrics"])


def get_sonar_metrics() -> dict[str, Any]:
    payload = load_sonar_payload()
    return dict(payload["metrics"])


def get_fruits_metrics() -> dict[str, Any]:
    payload = load_fruits_payload()
    return dict(payload["metrics"])


def _training_from_payload(payload: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    stored = payload.get("training")
    if isinstance(stored, dict):
        merged = {**defaults, **stored}
        return merged
    return defaults


def get_pokemon_training_info() -> dict[str, Any]:
    payload = load_pokemon_payload()
    metrics = payload.get("metrics", {})
    defaults = {
        "learning_paradigm": "supervised",
        "learning_paradigm_label": "Apprentissage supervisé",
        "task_type": "regression",
        "task_type_label": "Régression",
        "target_column": payload.get("target_column", "POURCENTAGE"),
        "target_description": "Taux de victoire (POURCENTAGE)",
        "algorithm": metrics.get("best_model", payload.get("model_name", "N/A")),
        "evaluation_metric": "R²",
        "train_test_split": "80% entraînement / 20% validation",
        "feature_count": len(payload.get("feature_columns", [])),
        "models_compared": [],
    }
    return _training_from_payload(payload, defaults)


def get_sonar_training_info() -> dict[str, Any]:
    payload = load_sonar_payload()
    metrics = payload.get("metrics", {})
    defaults = {
        "learning_paradigm": "supervised",
        "learning_paradigm_label": "Apprentissage supervise",
        "task_type": "classification",
        "task_type_label": "Classification",
        "target_column": payload.get("target_column", "LABEL"),
        "target_description": "Classe sonar: R (Rock) / M (Mine)",
        "algorithm": metrics.get("best_model", payload.get("model_name", "N/A")),
        "evaluation_metric": "Accuracy + F1",
        "pipeline_steps": [
            "Normalisation des donnees sonar",
            "Train/validation split stratified",
            "Comparaison des modeles de classification",
        ],
        "train_test_split": "80% entrainement / 20% validation",
        "feature_count": metrics.get("features", payload.get("feature_count", 60)),
    }
    return _training_from_payload(payload, defaults)


def get_fruits_training_info() -> dict[str, Any]:
    payload = load_fruits_payload()
    metrics = payload.get("metrics", {})
    defaults = {
        "learning_paradigm": "unsupervised",
        "learning_paradigm_label": "Apprentissage non supervise",
        "task_type": "clustering",
        "task_type_label": "Clustering",
        "algorithm": payload.get("model_name", "StandardScaler + KMeans"),
        "evaluation_metric": "Silhouette",
        "pipeline_steps": [
            "Lecture du dataset fruits",
            "Normalisation des variables",
            "KMeans avec selection de k via silhouette",
        ],
        "n_clusters": metrics.get("n_clusters", 2),
        "feature_count": metrics.get("features", payload.get("feature_count", 2)),
    }
    return _training_from_payload(payload, defaults)


def get_pokemon_model_comparison() -> list[dict[str, Any]]:
    payload = load_pokemon_payload()
    comparison = payload.get("comparison", [])
    if comparison:
        return list(comparison)
    return []


def get_sonar_model_comparison() -> list[dict[str, Any]]:
    payload = load_sonar_payload()
    comparison = payload.get("comparison", [])
    if comparison:
        return list(comparison)
    return []


def get_fruits_feature_columns() -> list[str]:
    payload = load_fruits_payload()
    return list(payload.get("feature_columns", []))
