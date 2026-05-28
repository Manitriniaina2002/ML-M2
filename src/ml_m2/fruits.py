from __future__ import annotations

import joblib
import numpy as np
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


def explain_cluster_with_shap(sample: pd.DataFrame, background_size: int = 50, nsamples: int = 100) -> dict:
    try:
        import shap
    except ImportError as error:  # pragma: no cover - handled in the UI
        raise RuntimeError("SHAP n'est pas installe dans l'environnement") from error

    payload = joblib.load(MODEL_PATH)
    pipeline: Pipeline = payload["model"]
    feature_columns = list(payload.get("feature_columns", list(sample.columns)))
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    kmeans: KMeans = pipeline.named_steps["kmeans"]

    normalized_sample = sample.loc[:, feature_columns].copy()
    features = load_features().loc[:, feature_columns]
    background = features.sample(n=min(background_size, len(features)), random_state=42)

    def proximity_score(data: np.ndarray | pd.DataFrame) -> np.ndarray:
        if isinstance(data, pd.DataFrame):
            dataframe = data.loc[:, feature_columns]
        else:
            dataframe = pd.DataFrame(data, columns=feature_columns)

        scaled = scaler.transform(dataframe)
        distances = kmeans.transform(scaled)
        return -np.min(distances, axis=1)

    explainer = shap.KernelExplainer(proximity_score, background)
    shap_values = explainer.shap_values(normalized_sample, nsamples=nsamples)
    predicted_cluster = int(pipeline.predict(normalized_sample)[0])

    cluster_shap_values = np.asarray(shap_values)[0]

    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        base_value = float(expected_value[predicted_cluster])
    else:
        base_value = float(expected_value)

    contribution_frame = pd.DataFrame(
        {
            "feature": feature_columns,
            "value": normalized_sample.iloc[0].tolist(),
            "shap_value": cluster_shap_values.tolist(),
        }
    ).sort_values("shap_value", ascending=True)

    return {
        "cluster": predicted_cluster,
        "base_value": base_value,
        "feature_columns": feature_columns,
        "contributions": contribution_frame,
        "proximity_score": float(proximity_score(normalized_sample)[0]),
    }
