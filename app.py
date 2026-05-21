"""Top-level Streamlit entrypoint delegating to `hf_space.app`.

This keeps local and Hugging Face execution consistent while allowing
`pages/` to be discovered from the repository root.
"""

from pathlib import Path
import importlib.util
import sys


def _delegate():
    try:
        from hf_space.app import main

        main()
    except Exception:
        # Fallback when package import resolution differs on some hosts.
        target = Path(__file__).parent / "hf_space" / "app.py"
        spec = importlib.util.spec_from_file_location("hf_space.app", str(target))
        module = importlib.util.module_from_spec(spec)
        sys.modules["hf_space.app"] = module
        spec.loader.exec_module(module)
        module.main()


if __name__ == "__main__":
    _delegate()
