from __future__ import annotations

from scripts._bootstrap import ensure_src_on_path


ensure_src_on_path()

from ml_m2.presentation.streamlit.app import main  # noqa: E402


if __name__ == "__main__":
    main()
