#!/usr/bin/env python3
"""Upload large files (>10MB) directly to a Hugging Face Space repo using HF_TOKEN.

This is used by the GitHub Actions deploy workflow to avoid git push rejections
for files larger than 10MB. The script uploads files and returns exit code 0.
"""
import os
from pathlib import Path
import sys
from huggingface_hub import HfApi


def find_large_files(base: Path, threshold_bytes: int = 10 * 1024 * 1024):
    for p in base.rglob("*"):
        if p.is_file() and p.stat().st_size > threshold_bytes:
            yield p


def main():
    repo = os.environ.get("HF_SPACE_REPO") or os.environ.get("HF_SPACE_REPO_PREVIEW")
    token = os.environ.get("HF_TOKEN")
    if not repo or not token:
        print("HF_SPACE_REPO_PREVIEW or HF_SPACE_REPO and HF_TOKEN must be set in environment", file=sys.stderr)
        sys.exit(2)

    # Look in the deploy bundle and in the original source dirs.
    # In CI we sometimes strip large files from `hf-deploy` before pushing,
    # so also check the repository source paths so uploads still succeed.
    base_dirs = [
        Path("hf-deploy/hf_space"),
        Path("hf-deploy/modele"),
        Path("hf_space"),
        Path("modele"),
    ]
    api = HfApi()
    uploaded = []

    for base in base_dirs:
        if not base.exists():
            continue
        for f in find_large_files(base):
            # path in repo: if the file comes from hf-deploy, keep the same
            # relative path. If it comes from the repository source dirs
            # (e.g. `hf_space` or `modele`), use its repository-relative path.
            try:
                rel = f.relative_to("hf-deploy")
                path_in_repo = str(rel).replace("\\", "/")
            except Exception:
                path_in_repo = str(f).replace("\\", "/")
            print(f"Uploading {f} -> {repo}:{path_in_repo}")
            try:
                api.upload_file(
                    path_or_fileobj=str(f),
                    path_in_repo=path_in_repo,
                    repo_id=repo,
                    token=token,
                    commit_message=f"Upload large file {path_in_repo} (CI)"
                )
                uploaded.append(path_in_repo)
            except Exception as e:
                print(f"Failed to upload {f}: {e}", file=sys.stderr)
                sys.exit(3)

    if uploaded:
        print("Uploaded files:")
        for u in uploaded:
            print(" -", u)
    else:
        print("No large files found to upload.")


if __name__ == "__main__":
    main()
