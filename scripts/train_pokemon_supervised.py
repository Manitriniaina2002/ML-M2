from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def _read_pokedex(data_dir: Path) -> pd.DataFrame:
    pokedex_path = data_dir / "pokedex.csv"
    if not pokedex_path.exists():
        raise FileNotFoundError(f"Fichier introuvable: {pokedex_path}")

    df = pd.read_csv(pokedex_path)
    df.columns = [column.strip() for column in df.columns]
    return df


def _read_combats(data_dir: Path) -> pd.DataFrame:
    combats_path = data_dir / "combats.csv"
    if not combats_path.exists():
        raise FileNotFoundError(f"Fichier introuvable: {combats_path}")

    df = pd.read_csv(combats_path)
    df.columns = [column.strip() for column in df.columns]
    return df


def _prepare_dataset(data_dir: Path, target_col: str) -> tuple[pd.DataFrame, list[str]]:
    pokedex = _read_pokedex(data_dir)
    combats = _read_combats(data_dir)

    if "LEGENDAIRE" in pokedex.columns:
        pokedex["LEGENDAIRE"] = pokedex["LEGENDAIRE"].astype(str).str.upper().map({"TRUE": 1, "FALSE": 0})
        pokedex["LEGENDAIRE"] = pokedex["LEGENDAIRE"].fillna(0).astype(int)

    premier_counts = combats["POKEMON_PREMIER"].value_counts()
    second_counts = combats["POKEMON_SECOND"].value_counts()
    wins_counts = combats["GAGNANT"].value_counts()

    total_combats = premier_counts.add(second_counts, fill_value=0)

    combat_stats = pd.DataFrame(index=total_combats.index)
    combat_stats["NBR_COMBATS"] = total_combats
    combat_stats["NBR_VICTOIRES"] = wins_counts.reindex(combat_stats.index).fillna(0)
    combat_stats["POURCENTAGE"] = combat_stats["NBR_VICTOIRES"] / combat_stats["NBR_COMBATS"].replace(0, 1)

    if "NUMERO" not in pokedex.columns:
        raise ValueError("La colonne NUMERO est obligatoire dans pokedex.csv")

    dataset = pokedex.merge(combat_stats, left_on="NUMERO", right_index=True, how="left")

    candidate_features = [
        "POINTS_DE_VIE",
        "NIVEAU_ATTAQUE",
        "NIVEAU_DEFENSE",
        "NIVEAU_ATTAQUE_SPECIALE",
        "NIVEAU_DEFENSE_SPECIALE",
        "VITESSE",
        "GENERATION",
        "LEGENDAIRE",
        "NBR_COMBATS",
        "NBR_VICTOIRES",
        "POURCENTAGE",
    ]

    selected_features = [column for column in candidate_features if column in dataset.columns]
    if not selected_features:
        raise ValueError("Aucune feature numérique attendue trouvée dans le dataset Pokémon")

    if target_col not in dataset.columns:
        raise ValueError(f"La cible '{target_col}' est absente du dataset")

    dataset = dataset.dropna(subset=[target_col]).copy()
    dataset[selected_features] = dataset[selected_features].apply(pd.to_numeric, errors="coerce")
    dataset[selected_features] = dataset[selected_features].fillna(dataset[selected_features].median(numeric_only=True))

    return dataset, selected_features


def _tune_model(X_train: pd.DataFrame, y_train: pd.Series, random_state: int) -> tuple[object, pd.DataFrame]:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    searches = [
        (
            "random_forest",
            RandomForestClassifier(random_state=random_state, n_jobs=-1, class_weight="balanced_subsample"),
            {
                "n_estimators": [300, 500, 700, 900],
                "max_depth": [None, 12, 18, 24, 32],
                "min_samples_split": [2, 4, 8, 12],
                "min_samples_leaf": [1, 2, 3, 5],
                "max_features": ["sqrt", "log2", None],
            },
        ),
        (
            "extra_trees",
            ExtraTreesClassifier(random_state=random_state, n_jobs=-1, class_weight="balanced"),
            {
                "n_estimators": [400, 600, 800, 1000],
                "max_depth": [None, 12, 18, 24, 32],
                "min_samples_split": [2, 4, 8, 12],
                "min_samples_leaf": [1, 2, 3, 5],
                "max_features": ["sqrt", "log2", None],
            },
        ),
    ]

    rows = []
    best_estimator = None
    best_score = -1.0

    for model_name, estimator, param_space in searches:
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_space,
            n_iter=8,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            random_state=random_state,
            verbose=0,
        )
        search.fit(X_train, y_train)

        rows.append(
            {
                "model": model_name,
                "best_cv_f1_macro": float(search.best_score_),
                "best_params": json.dumps(search.best_params_, ensure_ascii=False),
            }
        )

        if search.best_score_ > best_score:
            best_score = float(search.best_score_)
            best_estimator = search.best_estimator_

    leaderboard = pd.DataFrame(rows).sort_values("best_cv_f1_macro", ascending=False).reset_index(drop=True)
    return best_estimator, leaderboard


def train(data_dir: Path, output_dir: Path, target_col: str, test_size: float, random_state: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset, feature_names = _prepare_dataset(data_dir, target_col)

    X = dataset[feature_names]
    y = dataset[target_col].astype(str)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    best_model, leaderboard = _tune_model(X_train_scaled, y_train, random_state=random_state)
    y_pred = best_model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_.tolist(),
        output_dict=True,
        zero_division=0,
    )
    conf_matrix = confusion_matrix(y_test, y_pred)

    joblib.dump({"scaler": scaler, "model": best_model}, output_dir / "pokemon_supervised.pkl")
    joblib.dump(label_encoder, output_dir / "pokemon_label_encoder.pkl")
    leaderboard.to_csv(output_dir / "pokemon_model_comparison.csv", index=False)

    with (output_dir / "pokemon_feature_names.json").open("w", encoding="utf-8") as handle:
        json.dump(feature_names, handle, ensure_ascii=False, indent=2)

    metrics = {
        "target_column": target_col,
        "n_samples": int(len(dataset)),
        "n_features": int(len(feature_names)),
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "best_model": type(best_model).__name__,
        "classification_report": report,
    }
    with (output_dir / "pokemon_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(conf_matrix, interpolation="nearest")
    ax.set_title("Matrice de confusion - Pokémon")
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    plt.tight_layout()
    fig.savefig(output_dir / "pokemon_confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"[OK] Modèle supervisé sauvegardé: {output_dir / 'pokemon_supervised.pkl'}")
    print(f"[OK] Accuracy test: {accuracy:.4f}")
    print(f"[OK] F1 macro test: {f1_macro:.4f}")
    print(f"[OK] Leaderboard: {output_dir / 'pokemon_model_comparison.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement supervisé Pokémon")
    parser.add_argument("--data-dir", type=Path, default=Path("data") / "Pokedex", help="Dossier contenant pokedex.csv et combats.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("modele"), help="Dossier de sortie des artefacts")
    parser.add_argument("--target", type=str, default="TYPE_1", help="Colonne cible à prédire")
    parser.add_argument("--test-size", type=float, default=0.2, help="Part du dataset pour le test")
    parser.add_argument("--random-state", type=int, default=42, help="Graine aléatoire")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        target_col=args.target,
        test_size=args.test_size,
        random_state=args.random_state,
    )
