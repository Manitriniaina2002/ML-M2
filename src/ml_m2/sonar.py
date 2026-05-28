import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml_m2.paths import ARTIFACT_DIR, ROOT_DIR, ensure_artifact_dir


DATA_PATH = ROOT_DIR / "data" / "sonar.all-data.csv"
MODEL_PATH = ARTIFACT_DIR / "sonar_supervised_classifier.joblib"
METRICS_PATH = ARTIFACT_DIR / "sonar_metrics.json"


def load_dataset() -> pd.DataFrame:
    dataframe = pd.read_csv(DATA_PATH, header=None)
    feature_columns = [f"F{i:02d}" for i in range(1, 61)]
    dataframe.columns = [*feature_columns, "LABEL"]
    for column in feature_columns:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")
    dataframe["LABEL"] = dataframe["LABEL"].astype(str).str.strip().str.upper()
    return dataframe.dropna(axis=0, how="any").copy()


def compare_models(
    x_train: pd.DataFrame,
    x_valid: pd.DataFrame,
    y_train: pd.Series,
    y_valid: pd.Series,
) -> pd.DataFrame:
    model_specs = {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000))]
        ),
        "SVC (RBF)": Pipeline(
            [("scaler", StandardScaler()), ("model", SVC(kernel="rbf", C=10, gamma="scale"))]
        ),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "K-Neighbors": Pipeline(
            [("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=7))]
        ),
    }

    rows = []
    for name, model in model_specs.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_valid)
        rows.append(
            {
                "Modele": name,
                "Accuracy": float(accuracy_score(y_valid, predictions)),
                "F1": float(f1_score(y_valid, predictions, pos_label="M")),
                "Model": model,
            }
        )
    return pd.DataFrame(rows).sort_values(["Accuracy", "F1"], ascending=False).reset_index(drop=True)


def train_sonar_model() -> dict:
    dataset = load_dataset()
    feature_columns = [column for column in dataset.columns if column != "LABEL"]
    x = dataset[feature_columns]
    y = dataset["LABEL"]

    x_train, x_valid, y_train, y_valid = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    results = compare_models(x_train, x_valid, y_train, y_valid)
    best_row = results.iloc[0]
    best_model = best_row["Model"]
    best_predictions = best_model.predict(x_valid)

    comparison_records = results.drop(columns=["Model"]).to_dict(orient="records")
    metrics = {
        "rows": int(dataset.shape[0]),
        "features": int(len(feature_columns)),
        "best_model": str(best_row["Modele"]),
        "validation_accuracy": float(accuracy_score(y_valid, best_predictions)),
        "validation_f1": float(f1_score(y_valid, best_predictions, pos_label="M")),
    }
    training = {
        "learning_paradigm": "supervised",
        "learning_paradigm_label": "Apprentissage supervise",
        "task_type": "classification",
        "task_type_label": "Classification",
        "target_column": "LABEL",
        "target_description": "Classe sonar: R (Rock) / M (Mine)",
        "algorithm": str(best_row["Modele"]),
        "evaluation_metric": "Accuracy + F1",
        "pipeline_steps": [
            "Normalisation des 60 bandes de frequences",
            "Train/validation split stratified",
            "Comparaison de modeles de classification",
        ],
        "train_test_split": "80% entrainement / 20% validation",
        "feature_count": len(feature_columns),
        "models_compared": [row["Modele"] for row in comparison_records],
    }

    ensure_artifact_dir()
    joblib.dump(
        {
            "model_name": str(best_row["Modele"]),
            "model": best_model,
            "feature_columns": feature_columns,
            "target_column": "LABEL",
            "metrics": metrics,
            "training": training,
            "comparison": comparison_records,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(pd.Series(metrics).to_json(indent=2), encoding="utf-8")

    return {"metrics": metrics, "comparison": results.drop(columns=["Model"]), "model_path": MODEL_PATH}
