import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError

ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_SPACE_REPO = "Manitriniaina2002/ML-M2"
DEFAULT_PREVIEW_MODEL_REPO = "Manitriniaina2002/ML-M2-preview"

SPACE_README = f"""---
title: ML-M2 Platform
emoji: 📊
colorFrom: purple
colorTo: blue
sdk: streamlit
sdk_version: "1.32.0"
app_file: app.py
pinned: false
python_version: "3.12"
---

# ML-M2 Streamlit dashboard

Live dashboard for Pokémon win-rate prediction and Sonar clustering.

Models are loaded at startup from the **preview** Hugging Face model repository
(`{DEFAULT_PREVIEW_MODEL_REPO}` by default, override with the `HF_MODEL_REPO` Space variable).
"""

UPLOAD_IGNORE = [
    ".git/*",
    "**/.git/**",
    ".github/*",
    "**/.github/**",
    "artifacts/*",
    "**/artifacts/**",
    "__pycache__/*",
    "**/__pycache__/**",
    ".venv/*",
    "**/.venv/**",
    "*.pyc",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy the Streamlit app to a Hugging Face Space")
    parser.add_argument(
        "--space-repo",
        default=os.getenv("HF_SPACE_REPO", DEFAULT_SPACE_REPO),
        help="Hugging Face Space repo id (username/space-name)",
    )
    parser.add_argument(
        "--model-repo",
        default=os.getenv("HF_MODEL_REPO_PREVIEW", DEFAULT_PREVIEW_MODEL_REPO),
        help="Hugging Face model repo id used by the app at runtime",
    )
    parser.add_argument("--token-env", default="HF_TOKEN", help="Environment variable for HF token")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = os.getenv(args.token_env)
    if not token:
        raise RuntimeError(f"Missing environment variable: {args.token_env}")

    api = HfApi(token=token)
    space_exists = False
    try:
        api.space_info(repo_id=args.space_repo)
        space_exists = True
    except HfHubHTTPError:
        pass

    if not space_exists:
        try:
            api.create_repo(repo_id=args.space_repo, repo_type="space", exist_ok=True)
        except HfHubHTTPError as error:
            raise RuntimeError(
                f"Could not create Space {args.space_repo}. "
                "If a model repo already uses this id, create the Space manually on "
                "https://huggingface.co/new (Streamlit SDK) or use a dedicated Space name."
            ) from error

    api.upload_file(
        path_or_fileobj=SPACE_README.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.space_repo,
        repo_type="space",
        commit_message="Configure Streamlit Space README",
    )

    upload_ignore = [*UPLOAD_IGNORE, "README.md"]
    api.upload_folder(
        folder_path=str(ROOT_DIR),
        path_in_repo=".",
        repo_id=args.space_repo,
        repo_type="space",
        ignore_patterns=upload_ignore,
        commit_message="Deploy Streamlit dashboard",
    )

    api.add_space_variable(
        repo_id=args.space_repo,
        key="HF_MODEL_REPO",
        value=args.model_repo,
    )
    api.add_space_variable(
        repo_id=args.space_repo,
        key="HF_MODEL_REPO_PREVIEW",
        value=args.model_repo,
    )

    print(f"Deployed Space: https://huggingface.co/spaces/{args.space_repo}")
    print(f"Space loads models from: {args.model_repo}")


if __name__ == "__main__":
    main()
