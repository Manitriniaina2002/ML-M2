import joblib
import pandas as pd

from ml_m2.paths import ARTIFACT_DIR


POKEMON_MODEL = ARTIFACT_DIR / "pokemon_supervised.joblib"
SONAR_MODEL = ARTIFACT_DIR / "sonar_supervised_classifier.joblib"
FRUITS_MODEL = ARTIFACT_DIR / "fruits_unsupervised_pipeline.joblib"


def smoke_test_pokemon() -> float:
    payload = joblib.load(POKEMON_MODEL)
    model = payload["model"]
    feature_columns = payload["feature_columns"]
    sample = pd.DataFrame([[45, 49, 49, 65, 65, 45, 1]], columns=feature_columns)
    return float(model.predict(sample)[0])


def smoke_test_sonar() -> str:
    payload = joblib.load(SONAR_MODEL)
    model = payload["model"]
    feature_columns = payload.get("feature_columns") or [f"F{i:02d}" for i in range(1, 61)]
    sample = pd.DataFrame(
        [[0.02, 0.0371, 0.0428, 0.0207, 0.0954, 0.0986, 0.1539, 0.1601, 0.3109, 0.2111, 0.1609, 0.1582, 0.2238, 0.0645, 0.0660, 0.2273, 0.3100, 0.2999, 0.5078, 0.4797, 0.5783, 0.5071, 0.4328, 0.5550, 0.6711, 0.6415, 0.7104, 0.8080, 0.6791, 0.3857, 0.1307, 0.2604, 0.5121, 0.7547, 0.8537, 0.8507, 0.6692, 0.6097, 0.4943, 0.2744, 0.0510, 0.2834, 0.2825, 0.4256, 0.2641, 0.1386, 0.1051, 0.1343, 0.0383, 0.0324, 0.0232, 0.0027, 0.0065, 0.0159, 0.0072, 0.0167, 0.0180, 0.0084, 0.0090, 0.0032]],
        columns=feature_columns,
    )
    return str(model.predict(sample)[0])


def smoke_test_fruits() -> int:
    payload = joblib.load(FRUITS_MODEL)
    model = payload["model"]
    feature_columns = payload.get("feature_columns") or ["feature_1", "feature_2"]
    sample = pd.DataFrame([[21.4, 12.6]], columns=feature_columns)
    return int(model.predict(sample)[0])


def validate_artifacts() -> None:
    if not POKEMON_MODEL.exists():
        raise FileNotFoundError(f"Missing {POKEMON_MODEL}")
    if not SONAR_MODEL.exists():
        raise FileNotFoundError(f"Missing {SONAR_MODEL}")
    if not FRUITS_MODEL.exists():
        raise FileNotFoundError(f"Missing {FRUITS_MODEL}")

