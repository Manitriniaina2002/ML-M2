import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Promote model artifacts from preview HF repo to prod HF repo")
    parser.add_argument("--source-repo", required=True, help="Preview repo id")
    parser.add_argument("--target-repo", required=True, help="Prod repo id")
    parser.add_argument("--token-env", default="HF_TOKEN", help="Environment variable name that stores HF token")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = os.getenv(args.token_env)
    if not token:
        raise RuntimeError(f"Missing environment variable: {args.token_env}")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.target_repo, repo_type="model", exist_ok=True)

    model_files = [
        "models/pokemon_supervised.joblib",
        "models/pokemon_metrics.json",
        "models/sonar_supervised_classifier.joblib",
        "models/sonar_metrics.json",
        "models/fruits_unsupervised_pipeline.joblib",
        "models/fruits_metrics.json",
    ]
    optional_files = ["README.md"]

    with TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        for path_in_repo in model_files + optional_files:
            try:
                downloaded = hf_hub_download(
                    repo_id=args.source_repo,
                    filename=path_in_repo,
                    repo_type="model",
                    token=token,
                )
            except EntryNotFoundError:
                if path_in_repo in optional_files:
                    print(f"Skipping optional file missing from preview: {path_in_repo}")
                    continue
                raise
            local_path = tmp / Path(path_in_repo).name
            local_path.write_bytes(Path(downloaded).read_bytes())
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=args.target_repo,
                repo_type="model",
                commit_message=f"Promote {path_in_repo} from preview",
            )

    print(f"Promoted artifacts from {args.source_repo} to {args.target_repo}")


if __name__ == "__main__":
    main()
