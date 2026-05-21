from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def _load_sonar(data_dir: Path) -> tuple[pd.DataFrame, pd.Series | None]:
    candidates = [
        data_dir / "sonar.all-data.csv",
        data_dir / "sonar.csv",
        data_dir / "sonar.all-data",
    ]

    source = next((path for path in candidates if path.exists()), None)
    if source is None:
        raise FileNotFoundError(f"Aucun dataset sonar trouvé dans {data_dir}")

    df = pd.read_csv(source, header=None)

    label_col = df.iloc[:, -1]
    has_label = not pd.api.types.is_numeric_dtype(label_col)
    labels = label_col.astype(str) if has_label else None

    features = df.iloc[:, :-1] if has_label else df.copy()
    features = features.apply(pd.to_numeric, errors="coerce").dropna()

    return features, labels


def _select_best_k(X_scaled, k_min: int, k_max: int, random_state: int) -> tuple[int, dict]:
    best_k = k_min
    best_score = -1.0
    scores = {}

    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        clusters = model.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, clusters)
        scores[str(k)] = float(score)
        if score > best_score:
            best_score = float(score)
            best_k = k

    return best_k, scores


def train(data_dir: Path, output_dir: Path, n_clusters: int, random_state: int, auto_k: bool, k_min: int, k_max: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    X_df, labels = _load_sonar(data_dir)
    X = X_df.values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if auto_k:
        n_clusters, silhouette_grid = _select_best_k(X_scaled, k_min=k_min, k_max=k_max, random_state=random_state)
    else:
        silhouette_grid = {}

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    cluster_ids = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    silhouette = silhouette_score(X_scaled, cluster_ids) if n_clusters > 1 else None

    joblib.dump(kmeans, output_dir / "sonar_kmeans.pkl")
    joblib.dump(pca, output_dir / "sonar_pca.pkl")
    joblib.dump(scaler, output_dir / "sonar_scaler.pkl")

    out = pd.DataFrame({"pc1": X_pca[:, 0], "pc2": X_pca[:, 1], "cluster": cluster_ids})
    if labels is not None and len(labels) >= len(out):
        out["label"] = labels.iloc[: len(out)].values
    out.to_csv(output_dir / "sonar_clusters.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(out["pc1"], out["pc2"], c=out["cluster"], cmap="tab10", alpha=0.85)
    ax.set_title("Sonar - PCA + KMeans")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    plt.colorbar(sc, ax=ax, label="Cluster")
    plt.tight_layout()
    fig.savefig(output_dir / "sonar_pca_clusters.png", dpi=150)
    plt.close(fig)

    metrics = {
        "n_samples": int(len(X_df)),
        "n_features": int(X_df.shape[1]),
        "n_clusters": int(n_clusters),
        "auto_k": bool(auto_k),
        "silhouette_grid": silhouette_grid,
        "inertia": float(kmeans.inertia_),
        "silhouette_score": float(silhouette) if silhouette is not None else None,
        "explained_variance_ratio": [float(value) for value in pca.explained_variance_ratio_],
    }
    with (output_dir / "sonar_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    print(f"[OK] Modèle non supervisé sauvegardé: {output_dir / 'sonar_kmeans.pkl'}")
    print(f"[OK] Inertia: {kmeans.inertia_:.4f}")
    if silhouette is not None:
        print(f"[OK] Silhouette score: {silhouette:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement non supervisé Sonar (PCA + KMeans)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dossier contenant sonar.all-data.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("modele"), help="Dossier de sortie des artefacts")
    parser.add_argument("--n-clusters", type=int, default=2, help="Nombre de clusters KMeans")
    parser.add_argument("--auto-k", action="store_true", help="Active la sélection automatique du meilleur k via silhouette score")
    parser.add_argument("--k-min", type=int, default=2, help="k minimum pour la recherche auto")
    parser.add_argument("--k-max", type=int, default=6, help="k maximum pour la recherche auto")
    parser.add_argument("--random-state", type=int, default=42, help="Graine aléatoire")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        n_clusters=args.n_clusters,
        random_state=args.random_state,
        auto_k=args.auto_k,
        k_min=args.k_min,
        k_max=args.k_max,
    )
