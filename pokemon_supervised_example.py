from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from tabpfn import TabPFNClassifier
except ImportError:  # pragma: no cover - fallback for lean/local environments
    TabPFNClassifier = None

from sklearn.ensemble import RandomForestClassifier


DATA_PATH = Path("data/Pokedex/dataset.csv")
MODEL_DIR = Path("modele")
MODEL_PATH = MODEL_DIR / "pokemon_type_1_classifier.joblib"


def load_dataset() -> pd.DataFrame:
    dataset = pd.read_csv(DATA_PATH, sep="\t")
    dataset.columns = [column.strip() for column in dataset.columns]

    legendary = dataset["LEGENDAIRE"]
    if legendary.dtype == bool:
        dataset["LEGENDAIRE"] = legendary.astype(int)
    else:
        normalized = legendary.astype(str).str.strip().str.upper()
        dataset["LEGENDAIRE"] = normalized.map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0})

    return dataset


def prepare_features(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, LabelEncoder]:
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

    working_set = dataset[feature_columns + ["TYPE_1"]].dropna(axis=0, how="any").copy()
    features = working_set[feature_columns].copy()
    target_encoder = LabelEncoder()
    target = target_encoder.fit_transform(working_set["TYPE_1"])

    return features, pd.Series(target, name="TYPE_1"), target_encoder


def build_model() -> tuple[str, object]:
    if TabPFNClassifier is not None:
        return "TabPFNClassifier", TabPFNClassifier()

    return (
        "RandomForestClassifier",
        RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced_subsample",
        ),
    )


def train_model(features: pd.DataFrame, target: pd.Series) -> tuple[str, object, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    model_name, model = build_model()

    try:
        model.fit(x_train, y_train)
        return model_name, model, x_train, x_test, y_train, y_test
    except Exception as exc:
        if model_name == "TabPFNClassifier":
            print(f"TabPFN unavailable in this environment ({exc.__class__.__name__}: {exc}). Falling back to RandomForestClassifier.")
            fallback_model = RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced_subsample",
            )
            fallback_model.fit(x_train, y_train)
            return "RandomForestClassifier", fallback_model, x_train, x_test, y_train, y_test
        raise


def main() -> None:
    dataset = load_dataset()
    features, target, target_encoder = prepare_features(dataset)
    model_name, model, x_train, x_test, y_train, y_test = train_model(features, target)

    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    print(f"Rows: {len(dataset)}")
    print(f"Features: {list(features.columns)}")
    print(f"Model: {model_name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print()
    print(
        classification_report(
            y_test,
            predictions,
            labels=list(range(len(target_encoder.classes_))),
            target_names=target_encoder.classes_,
            zero_division=0,
        )
    )

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model_name": model_name,
            "model": model,
            "label_encoder": target_encoder,
            "feature_columns": list(features.columns),
        },
        MODEL_PATH,
    )
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()