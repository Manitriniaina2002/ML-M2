import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from ml_m2.paths import ARTIFACT_DIR, POKEDEX_DIR, ensure_artifact_dir


POKEDEX_PATH = POKEDEX_DIR / "pokedex.csv"
COMBATS_PATH = POKEDEX_DIR / "combats.csv"
MODEL_PATH = ARTIFACT_DIR / "pokemon_supervised.joblib"
METRICS_PATH = ARTIFACT_DIR / "pokemon_metrics.json"


def load_pokedex() -> pd.DataFrame:
    dataframe = pd.read_csv(POKEDEX_PATH, sep=",")
    dataframe.columns = [column.strip() for column in dataframe.columns]

    if "LEGENDAIRE" in dataframe.columns:
        normalized = dataframe["LEGENDAIRE"].astype(str).str.strip().str.upper()
        dataframe["LEGENDAIRE"] = normalized.map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0})

    if "NOM" in dataframe.columns:
        dataframe["NOM"] = dataframe["NOM"].fillna("Colossinge")

    return dataframe


def load_combats() -> pd.DataFrame:
    return pd.read_csv(COMBATS_PATH, sep=",")


def build_training_frame() -> pd.DataFrame:
    pokedex = load_pokedex()
    combats = load_combats().rename(columns=lambda column: column.strip())

    nb_premier = combats.groupby("POKEMON_PREMIER").count()
    nb_second = combats.groupby("POKEMON_SECOND").count()
    nb_victoires = combats.groupby("GAGNANT").count()

    aggregated = combats.groupby("GAGNANT").count().sort_index()
    aggregated["NBR_COMBATS"] = nb_premier.GAGNANT + nb_second.GAGNANT
    aggregated["NBR_VICTOIRES"] = nb_victoires.POKEMON_PREMIER
    aggregated["POURCENTAGE"] = nb_victoires.POKEMON_PREMIER / (
        nb_premier.GAGNANT + nb_second.GAGNANT
    )

    merged = pokedex.merge(aggregated, left_on="NUMERO", right_index=True, how="left")
    return merged.rename(columns={" NIVEAU_ATTAQUE_SPECIALE": "NIVEAU_ATTAQUE_SPECIALE"})


def compare_models(
    x_train: pd.DataFrame,
    x_valid: pd.DataFrame,
    y_train: pd.Series,
    y_valid: pd.Series,
) -> pd.DataFrame:
    model_specs = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=0),
        "Random Forest": RandomForestRegressor(random_state=0, n_estimators=300),
        "SVR": Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf", C=100, gamma="scale"))]),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0),
        "K-Neighbors": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=5))]),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "Lasso": Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=0.001, random_state=0, max_iter=10000))]),
        "ElasticNet": Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=0, max_iter=10000))]),
    }

    rows = []
    for name, model in model_specs.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_valid)
        rows.append({"Modèle": name, "Précision R²": float(r2_score(y_valid, predictions)), "Model": model})

    return pd.DataFrame(rows).sort_values("Précision R²", ascending=False).reset_index(drop=True)


def train_pokemon_model() -> dict:
    training_frame = build_training_frame()

    feature_columns = [
        "POINTS_DE_VIE",
        "NIVEAU_ATTAQUE",
        "NIVEAU_DEFENSE",
        "NIVEAU_ATTAQUE_SPECIALE",
        "NIVEAU_DEFENSE_SPECIALE",
        "VITESSE",
        "GENERATION",
    ]
    target_column = "POURCENTAGE"

    dataset = training_frame[feature_columns + [target_column]].dropna(axis=0, how="any").copy()
    x = dataset[feature_columns]
    y = dataset[target_column]

    x_train, x_valid, y_train, y_valid = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=0,
    )

    resultats = compare_models(x_train, x_valid, y_train, y_valid)
    best_row = resultats.iloc[0]
    best_model = best_row["Model"]
    best_predictions = best_model.predict(x_valid)

    comparison_records = resultats.drop(columns=["Model"]).to_dict(orient="records")
    metrics = {
        "rows": int(len(dataset)),
        "best_model": str(best_row["Modèle"]),
        "best_r2": float(best_row["Précision R²"]),
        "validation_r2": float(r2_score(y_valid, best_predictions)),
    }
    training = {
        "learning_paradigm": "supervised",
        "learning_paradigm_label": "Apprentissage supervisé",
        "task_type": "regression",
        "task_type_label": "Régression",
        "target_column": target_column,
        "target_description": "Taux de victoire (POURCENTAGE)",
        "algorithm": str(best_row["Modèle"]),
        "evaluation_metric": "R²",
        "train_test_split": "80% entraînement / 20% validation",
        "feature_count": len(feature_columns),
        "models_compared": [row["Modèle"] for row in comparison_records],
    }

    ensure_artifact_dir()
    joblib.dump(
        {
            "model_name": best_row["Modèle"],
            "model": best_model,
            "feature_columns": feature_columns,
            "target_column": target_column,
            "metrics": metrics,
            "training": training,
            "comparison": comparison_records,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(pd.Series(metrics).to_json(indent=2), encoding="utf-8")

    return {
        "metrics": metrics,
        "comparison": resultats.drop(columns=["Model"]),
        "model_path": MODEL_PATH,
    }
