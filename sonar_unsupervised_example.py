from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/sonar.all-data.csv")
MODEL_DIR = Path("modele")
MODEL_PATH = MODEL_DIR / "sonar_unsupervised_pipeline.joblib"


def load_features() -> pd.DataFrame:
    dataset = pd.read_csv(DATA_PATH, header=None)
    features = dataset.iloc[:, :-1].apply(pd.to_numeric)
    return features


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("kmeans", KMeans(n_clusters=2, n_init=20, random_state=42)),
        ]
    )


def main() -> None:
    features = load_features()
    pipeline = build_pipeline()
    pipeline.fit(features)

    cluster_labels = pipeline.predict(features)
    transformed_features = pipeline.named_steps["pca"].transform(pipeline.named_steps["scaler"].transform(features))
    silhouette = silhouette_score(transformed_features, cluster_labels)
    inertia = pipeline.named_steps["kmeans"].inertia_

    print(f"Rows: {len(features)}")
    print(f"Features: {features.shape[1]}")
    print(f"PCA components: {pipeline.named_steps['pca'].n_components_}")
    print(f"Inertia: {inertia:.4f}")
    print(f"Silhouette: {silhouette:.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model_name": "PCA+KMeans",
            "model": pipeline,
            "feature_count": features.shape[1],
            "metrics": {
                "inertia": inertia,
                "silhouette": silhouette,
            },
        },
        MODEL_PATH,
    )
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()