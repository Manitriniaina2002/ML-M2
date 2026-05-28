from __future__ import annotations

import os
from pathlib import Path
from collections.abc import Iterable

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

from ml_m2.paths import ARTIFACT_DIR

_HF_MODEL_FILES = (
    ("models/pokemon_supervised.joblib", "pokemon_supervised.joblib"),
    ("models/pokemon_metrics.json", "pokemon_metrics.json"),
    ("models/sonar_supervised_classifier.joblib", "sonar_supervised_classifier.joblib"),
    ("models/sonar_metrics.json", "sonar_metrics.json"),
    ("models/fruits_unsupervised_pipeline.joblib", "fruits_unsupervised_pipeline.joblib"),
    ("models/fruits_metrics.json", "fruits_metrics.json"),
)

_REQUIRED_LOCAL = (
    "pokemon_supervised.joblib",
    "sonar_supervised_classifier.joblib",
    "fruits_unsupervised_pipeline.joblib",
)


def _running_on_hf_space() -> bool:
    return bool(os.getenv("SPACE_ID") or os.getenv("SPACE_REPO_NAME"))


def _default_model_repo() -> str:
    explicit = os.getenv("HF_MODEL_REPO")
    if explicit:
        return explicit
    if _running_on_hf_space():
        return os.getenv("HF_MODEL_REPO_PREVIEW") or "Manitriniaina2002/ML-M2-preview"
    return (
        os.getenv("HF_MODEL_REPO_PREVIEW")
        or os.getenv("HF_MODEL_REPO_PROD")
        or "Manitriniaina2002/ML-M2-preview"
    )


def _repo_candidates(repo_id: str | None) -> list[str]:
    candidates: list[str] = []

    def add(value: str | None) -> None:
        if value and value not in candidates:
            candidates.append(value)

    add(repo_id or _default_model_repo())
    add(os.getenv("HF_MODEL_REPO_PROD"))
    add(os.getenv("HF_MODEL_REPO_FALLBACK"))
    add("Manitriniaina2002/ML-M2")
    add("Manitriniaina2002/ML-M2-preview")
    return candidates


def _download_from_candidates(repo_ids: Iterable[str], path_in_repo: str, token: str | None) -> Path:
    last_error: Exception | None = None
    for candidate in repo_ids:
        try:
            downloaded = hf_hub_download(
                repo_id=candidate,
                filename=path_in_repo,
                repo_type="model",
                token=token,
            )
        except EntryNotFoundError as error:
            last_error = error
            continue
        return Path(downloaded)
    if last_error is not None:
        raise last_error
    raise FileNotFoundError(f"Unable to download {path_in_repo} from any configured Hugging Face repo")


def ensure_artifacts_from_hub(
    repo_id: str | None = None,
    token: str | None = None,
    *,
    force: bool = False,
) -> None:
    """Download model artifacts from a Hugging Face model repo into artifacts/."""
    repo_candidates = _repo_candidates(repo_id)
    token = token or os.getenv("HF_TOKEN")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    required_paths = [ARTIFACT_DIR / name for name in _REQUIRED_LOCAL]
    if not force and all(path.exists() for path in required_paths):
        return

    for path_in_repo, local_name in _HF_MODEL_FILES:
        dest = ARTIFACT_DIR / local_name
        if not force and dest.exists():
            continue
        downloaded = _download_from_candidates(repo_candidates, path_in_repo, token)
        dest.write_bytes(downloaded.read_bytes())
