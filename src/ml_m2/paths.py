from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
POKEDEX_DIR = DATA_DIR / "Pokedex"
ARTIFACT_DIR = ROOT_DIR / "artifacts"


def ensure_artifact_dir() -> Path:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACT_DIR
