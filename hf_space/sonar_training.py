"""Training shim for the deployed Sonar page.

This module exists in the Space bundle so the page can import safely at runtime.
When the full repository is available locally, it delegates to the real training
script. In the Space, the module still imports cleanly and only raises if the
training entrypoint is actually used.
"""

from __future__ import annotations

import os
from typing import Any


def train(*args: Any, **kwargs: Any) -> Any:
    if os.getenv("ML_M2_DISABLE_LOCAL_TRAINING") == "1":
        raise RuntimeError(
            "Training is disabled in this runtime. Use the CI/train scripts locally."
        )

    try:
        from scripts.train_sonar_unsupervised import train as real_train
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Training is not bundled in the deployed Space. Use the CI/train scripts locally."
        ) from exc

    return real_train(*args, **kwargs)
