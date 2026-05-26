from __future__ import annotations

from typing import Any

import pandas as pd

from ml_m2.infrastructure.artifacts import (
    list_artifact_status,
    load_pokemon_payload,
    load_sonar_payload,
)


def predict_pokemon_win_rate(sample: pd.DataFrame) -> float:
    payload = load_pokemon_payload()
    model = payload["model"]
    return float(model.predict(sample)[0])


def predict_sonar_cluster(sample: pd.DataFrame) -> int:
    payload = load_sonar_payload()
    model = payload["model"]
    return int(model.predict(sample)[0])


def get_pokemon_feature_columns() -> list[str]:
    payload = load_pokemon_payload()
    return list(payload["feature_columns"])


def get_pokemon_metrics() -> dict[str, Any]:
    payload = load_pokemon_payload()
    return dict(payload["metrics"])


def get_sonar_metrics() -> dict[str, Any]:
    payload = load_sonar_payload()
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
        "learning_paradigm": "unsupervised",
        "learning_paradigm_label": "Apprentissage non supervisé",
        "task_type": "clustering",
        "task_type_label": "Clustering",
        "algorithm": payload.get("model_name", "PCA + KMeans"),
        "evaluation_metric": "Silhouette",
        "pipeline_steps": [
            "StandardScaler (normalisation)",
            "PCA (95% de variance expliquée)",
            "KMeans (k=2 clusters)",
        ],
        "n_clusters": 2,
        "feature_count": metrics.get("features", payload.get("feature_count", 60)),
    }
    return _training_from_payload(payload, defaults)


def get_pokemon_model_comparison() -> list[dict[str, Any]]:
    payload = load_pokemon_payload()
    comparison = payload.get("comparison", [])
    if comparison:
        return list(comparison)
    return []
