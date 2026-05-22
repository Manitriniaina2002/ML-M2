"""Training shim for the deployed Space.

The Streamlit page imports this module at load time, so it must exist in the
Space bundle. When the full repository is available locally, the shim delegates
back to the real training script. In deployed Spaces, the wrapper imports cleanly
and only raises if training is actually invoked.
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
        from scripts.train_pokemon_supervised import train as real_train
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Training is not bundled in the deployed Space. Use the CI/train scripts locally."
        ) from exc

    return real_train(*args, **kwargs)
