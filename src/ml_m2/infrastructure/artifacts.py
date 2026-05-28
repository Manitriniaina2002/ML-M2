from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from ml_m2.domain.entities import ArtifactSummary
from ml_m2.paths import ARTIFACT_DIR


POKEMON_MODEL_PATH = ARTIFACT_DIR / "pokemon_supervised.joblib"
SONAR_MODEL_PATH = ARTIFACT_DIR / "sonar_supervised_classifier.joblib"
FRUITS_MODEL_PATH = ARTIFACT_DIR / "fruits_unsupervised_pipeline.joblib"


def artifact_paths() -> dict[str, Path]:
    return {
        "Pokemon": POKEMON_MODEL_PATH,
        "Sonar": SONAR_MODEL_PATH,
        "Fruits": FRUITS_MODEL_PATH,
    }


def list_artifact_status() -> list[ArtifactSummary]:
    return [
        ArtifactSummary(name, str(path), path.exists())
        for name, path in artifact_paths().items()
    ]


def load_payload(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}")
    return joblib.load(path)


def load_pokemon_payload() -> dict[str, Any]:
    return load_payload(POKEMON_MODEL_PATH)


def load_sonar_payload() -> dict[str, Any]:
    return load_payload(SONAR_MODEL_PATH)


def load_fruits_payload() -> dict[str, Any]:
    return load_payload(FRUITS_MODEL_PATH)
