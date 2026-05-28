from __future__ import annotations

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_m2.paths import ARTIFACT_DIR, ROOT_DIR, ensure_artifact_dir


DATA_PATH = ROOT_DIR / "data" / "fruits - fruits.csv"
MODEL_PATH = ARTIFACT_DIR / "fruits_unsupervised_pipeline.joblib"
METRICS_PATH = ARTIFACT_DIR / "fruits_metrics.json"


def load_features() -> pd.DataFrame:
    dataframe = pd.read_csv(DATA_PATH, header=None, names=["feature_1", "feature_2"])
    for column in dataframe.columns:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")
    return dataframe.dropna(axis=0, how="any").copy()


def _build_pipeline(n_clusters: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=n_clusters, n_init=20, random_state=42)),
        ]
    )


def _select_cluster_count(features: pd.DataFrame) -> tuple[Pipeline, int, float]:
    best_model: Pipeline | None = None
    best_k = 2
    best_silhouette = -1.0

    for k in range(2, 6):
        model = _build_pipeline(n_clusters=k)
        labels = model.fit_predict(features)
        scaled = model.named_steps["scaler"].transform(features)
        score = float(silhouette_score(scaled, labels))
        if score > best_silhouette:
            best_model = model
            best_k = k
            best_silhouette = score

    if best_model is None:
        raise RuntimeError("Could not train fruits clustering model")
    return best_model, best_k, best_silhouette


def train_fruits_model() -> dict:
    features = load_features()
    pipeline, clusters, silhouette = _select_cluster_count(features)
    labels = pipeline.predict(features)

    metrics = {
        "rows": int(features.shape[0]),
        "features": int(features.shape[1]),
        "n_clusters": int(clusters),
        "inertia": float(pipeline.named_steps["kmeans"].inertia_),
        "silhouette": float(silhouette),
    }
    training = {
        "learning_paradigm": "unsupervised",
        "learning_paradigm_label": "Apprentissage non supervise",
        "task_type": "clustering",
        "task_type_label": "Clustering",
        "algorithm": "StandardScaler + KMeans",
        "evaluation_metric": "Silhouette",
        "pipeline_steps": [
            "Lecture du dataset fruits (2 variables)",
            "Normalisation StandardScaler",
            "Selection du meilleur k (2 a 5) via silhouette",
            f"KMeans final (k={clusters})",
        ],
        "n_clusters": int(clusters),
        "feature_count": int(features.shape[1]),
    }

    ensure_artifact_dir()
    joblib.dump(
        {
            "model_name": "StandardScaler+KMeans",
            "model": pipeline,
            "feature_columns": list(features.columns),
            "metrics": metrics,
            "training": training,
            "cluster_distribution": pd.Series(labels).value_counts().sort_index().to_dict(),
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(pd.Series(metrics).to_json(indent=2), encoding="utf-8")

    return {"metrics": metrics, "model_path": MODEL_PATH}
