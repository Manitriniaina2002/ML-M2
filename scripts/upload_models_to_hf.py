import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload local model artifacts to a Hugging Face model repository")
    parser.add_argument("--repo-id", required=True, help="Hugging Face model repo id: username/repo")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory containing generated artifacts")
    parser.add_argument("--token-env", default="HF_TOKEN", help="Environment variable name that stores HF token")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = os.getenv(args.token_env)
    if not token:
        raise RuntimeError(f"Missing environment variable: {args.token_env}")

    artifacts = Path(args.artifacts_dir)
    required_files = [
        artifacts / "pokemon_supervised.joblib",
        artifacts / "pokemon_metrics.json",
        artifacts / "sonar_supervised_classifier.joblib",
        artifacts / "sonar_metrics.json",
        artifacts / "fruits_unsupervised_pipeline.joblib",
        artifacts / "fruits_metrics.json",
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing artifacts: {missing}")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)

    for path in required_files:
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"models/{path.name}",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {path.name}",
        )

    card = (
        "# ML-M2 Models\n\n"
        "This repository stores three artifacts:\n\n"
        "- models/pokemon_supervised.joblib\n"
        "- models/sonar_supervised_classifier.joblib\n"
        "- models/fruits_unsupervised_pipeline.joblib\n"
    )
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Update model card",
    )

    print(f"Uploaded artifacts to {args.repo_id}")


if __name__ == "__main__":
    main()
