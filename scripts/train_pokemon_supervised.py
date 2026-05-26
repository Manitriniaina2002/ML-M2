from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


DATA_PATH = Path("data/Pokedex/dataset.csv")
ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "pokemon_supervised.joblib"
METRICS_PATH = ARTIFACT_DIR / "pokemon_metrics.json"


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, sep="\t")
    df.columns = [c.strip() for c in df.columns]

    unnamed_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    if "LEGENDAIRE" in df.columns:
        normalized = df["LEGENDAIRE"].astype(str).str.strip().str.upper()
        df["LEGENDAIRE"] = normalized.map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0})

    return df


def main() -> None:
    df = load_dataset()

    feature_columns = [
        "POINTS_DE_VIE",
        "NIVEAU_ATTAQUE",
        "NIVEAU_DEFENSE",
        "NIVEAU_ATTAQUE_SPECIALE",
        "NIVEAU_DEFENSE_SPECIALE",
        "VITESSE",
        "GENERATION",
        "LEGENDAIRE",
    ]

    working = df[feature_columns + ["TYPE_1"]].dropna().copy()
    x = working[feature_columns]
    y_raw = working["TYPE_1"]

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced_subsample",
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "rows": int(len(working)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
    }

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model_name": "RandomForestClassifier",
            "model": model,
            "label_encoder": encoder,
            "feature_columns": feature_columns,
            "metrics": metrics,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(pd.Series(metrics).to_json(indent=2), encoding="utf-8")

    print("Pokemon training complete")
    print(metrics)
    print(f"Saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
