from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/sonar.all-data.csv")
ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "sonar_unsupervised_pipeline.joblib"
METRICS_PATH = ARTIFACT_DIR / "sonar_metrics.json"


def load_features() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, header=None)
    return df.iloc[:, :-1].apply(pd.to_numeric)


def main() -> None:
    x = load_features()

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("kmeans", KMeans(n_clusters=2, n_init=20, random_state=42)),
        ]
    )
    pipeline.fit(x)

    labels = pipeline.predict(x)
    x_scaled = pipeline.named_steps["scaler"].transform(x)
    x_pca = pipeline.named_steps["pca"].transform(x_scaled)

    metrics = {
        "rows": int(x.shape[0]),
        "features": int(x.shape[1]),
        "pca_components": int(pipeline.named_steps["pca"].n_components_),
        "inertia": float(pipeline.named_steps["kmeans"].inertia_),
        "silhouette": float(silhouette_score(x_pca, labels)),
    }

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model_name": "PCA+KMeans",
            "model": pipeline,
            "feature_count": int(x.shape[1]),
            "metrics": metrics,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(pd.Series(metrics).to_json(indent=2), encoding="utf-8")

    print("Sonar training complete")
    print(metrics)
    print(f"Saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
