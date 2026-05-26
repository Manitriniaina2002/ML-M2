import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_m2.paths import ARTIFACT_DIR, ROOT_DIR, ensure_artifact_dir


DATA_PATH = ROOT_DIR / "data" / "sonar.all-data.csv"
MODEL_PATH = ARTIFACT_DIR / "sonar_unsupervised_pipeline.joblib"
METRICS_PATH = ARTIFACT_DIR / "sonar_metrics.json"


def load_features() -> pd.DataFrame:
    dataframe = pd.read_csv(DATA_PATH, header=None)
    return dataframe.iloc[:, :-1].apply(pd.to_numeric)


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("kmeans", KMeans(n_clusters=2, n_init=20, random_state=42)),
        ]
    )


def train_sonar_model() -> dict:
    features = load_features()
    pipeline = build_pipeline()
    pipeline.fit(features)

    labels = pipeline.predict(features)
    scaled_features = pipeline.named_steps["scaler"].transform(features)
    pca_features = pipeline.named_steps["pca"].transform(scaled_features)

    n_clusters = int(pipeline.named_steps["kmeans"].n_clusters)
    metrics = {
        "rows": int(features.shape[0]),
        "features": int(features.shape[1]),
        "pca_components": int(pipeline.named_steps["pca"].n_components_),
        "inertia": float(pipeline.named_steps["kmeans"].inertia_),
        "silhouette": float(silhouette_score(pca_features, labels)),
    }
    training = {
        "learning_paradigm": "unsupervised",
        "learning_paradigm_label": "Apprentissage non supervisé",
        "task_type": "clustering",
        "task_type_label": "Clustering",
        "algorithm": "PCA + KMeans",
        "evaluation_metric": "Silhouette",
        "pipeline_steps": [
            "StandardScaler (normalisation)",
            "PCA (95% de variance expliquée)",
            f"KMeans (k={n_clusters} clusters)",
        ],
        "n_clusters": n_clusters,
    }

    ensure_artifact_dir()
    joblib.dump(
        {
            "model_name": "PCA+KMeans",
            "model": pipeline,
            "feature_count": int(features.shape[1]),
            "metrics": metrics,
            "training": training,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(pd.Series(metrics).to_json(indent=2), encoding="utf-8")

    return {"metrics": metrics, "model_path": MODEL_PATH}
