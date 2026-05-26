import argparse
import os

from _bootstrap import ensure_src_on_path


ensure_src_on_path()

from ml_m2.hf_artifacts import ensure_artifacts_from_hub  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download model artifacts from a Hugging Face model repository")
    parser.add_argument("--repo-id", required=True, help="Hugging Face model repo id: username/repo")
    parser.add_argument("--token-env", default="HF_TOKEN", help="Environment variable name that stores HF token")
    parser.add_argument("--force", action="store_true", help="Re-download even if artifacts already exist")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = os.getenv(args.token_env)
    if not token:
        raise RuntimeError(f"Missing environment variable: {args.token_env}")

    ensure_artifacts_from_hub(repo_id=args.repo_id, token=token, force=args.force)
    print(f"Downloaded artifacts from {args.repo_id}")


if __name__ == "__main__":
    main()
