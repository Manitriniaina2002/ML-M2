from __future__ import annotations

import streamlit as st

import ml_m2.infrastructure.hf_artifacts
from ml_m2.infrastructure.artifacts import ensure_local_artifacts, list_artifact_status
from ml_m2.presentation.streamlit.components import render_navigation
from ml_m2.presentation.streamlit.pages import (
    render_fruits_tab,
    render_info_tab,
    render_landing_page,
    render_pokemon_tab,
    render_sonar_tab,
)
from ml_m2.presentation.streamlit.styles import apply_styles


st.set_page_config(
    page_title="ML-M2 Platform",
    page_icon="\u25a3",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading models from Hugging Face...")
def _load_production_models() -> tuple[bool, str | None]:
    if all(summary.exists for summary in list_artifact_status()):
        return True, None

    try:
        ml_m2.infrastructure.hf_artifacts.ensure_artifacts_from_hub()
        return True, None
    except Exception:
        return (
            False,
            (
                "Les artefacts Hugging Face ne sont pas disponibles pour le moment. "
                "L'application continue avec les fichiers locaux si présents."
            ),
        )



def main() -> None:
    loaded, warning_message = _load_production_models()
    ensure_local_artifacts()
    apply_styles()

    if not loaded and warning_message:
        st.warning(warning_message)

    page = render_navigation()

    if page == "Accueil":
        render_landing_page()
    elif page == "Pokemon":
        render_pokemon_tab()
    elif page == "Sonar":
        render_sonar_tab()
    elif page == "Fruits":
        render_fruits_tab()
    elif page == "Documentation":
        render_info_tab()
