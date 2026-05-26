import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

MODEL_FILES = [
    "models/pokemon_supervised.joblib",
    "models/pokemon_metrics.json",
    "models/sonar_unsupervised_pipeline.joblib",
    "models/sonar_metrics.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download model artifacts from a Hugging Face model repository")
    parser.add_argument("--repo-id", required=True, help="Hugging Face model repo id: username/repo")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Local directory for downloaded artifacts")
    parser.add_argument("--token-env", default="HF_TOKEN", help="Environment variable name that stores HF token")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = os.getenv(args.token_env)
    if not token:
        raise RuntimeError(f"Missing environment variable: {args.token_env}")

    out_dir = Path(args.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path_in_repo in MODEL_FILES:
        downloaded = hf_hub_download(
            repo_id=args.repo_id,
            filename=path_in_repo,
            repo_type="model",
            token=token,
        )
        dest = out_dir / Path(path_in_repo).name
        dest.write_bytes(Path(downloaded).read_bytes())

    print(f"Downloaded artifacts from {args.repo_id} to {out_dir}")


if __name__ == "__main__":
    main()
