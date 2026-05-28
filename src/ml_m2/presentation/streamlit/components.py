from __future__ import annotations

import requests
import streamlit as st

from streamlit_extras.badges import badge
from streamlit_lottie import st_lottie
from streamlit_option_menu import option_menu


def load_lottieurl(url: str):
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            return response.json()
    except requests.RequestException:
        return None
    return None



def render_training_profile(title: str, training: dict) -> None:
    paradigm = training.get("learning_paradigm", "")
    task = training.get("task_type", "")
    paradigm_badge = "badge-supervised" if paradigm == "supervised" else "badge-unsupervised"
    if task == "regression":
        task_badge = "badge-regression"
    elif task == "classification":
        task_badge = "badge-classification"
    else:
        task_badge = "badge-clustering"
    pipeline_text = " -> ".join(training.get("pipeline_steps", [])) or "-"
    compared_text = ", ".join(training.get("models_compared", [])) or "-"

    st.markdown(
        f"""
        <div class="training-panel">
            <h4>{title}</h4>
            <div style="margin-bottom: 0.9rem;">
                <span class="training-badge {paradigm_badge}">{training.get('learning_paradigm_label', paradigm)}</span>
                <span class="training-badge {task_badge}">{training.get('task_type_label', task)}</span>
            </div>
            <div class="training-grid">
                <div class="training-item">
                    <div class="training-item-label">Type de tache</div>
                    <div class="training-item-value">{training.get('task_type_label', '-')}</div>
                </div>
                <div class="training-item">
                    <div class="training-item-label">Paradigme</div>
                    <div class="training-item-value">{training.get('learning_paradigm_label', '-')}</div>
                </div>
                <div class="training-item">
                    <div class="training-item-label">Algorithme retenu</div>
                    <div class="training-item-value">{training.get('algorithm', '-')}</div>
                </div>
                <div class="training-item">
                    <div class="training-item-label">Metrique d'evaluation</div>
                    <div class="training-item-value">{training.get('evaluation_metric', '-')}</div>
                </div>
                <div class="training-item">
                    <div class="training-item-label">Cible</div>
                    <div class="training-item-value">{training.get('target_description', '-')}</div>
                </div>
                <div class="training-item">
                    <div class="training-item-label">Decoupage</div>
                    <div class="training-item-value">{training.get('train_test_split', '-')}</div>
                </div>
                <div class="training-item" style="grid-column: 1 / -1;">
                    <div class="training-item-label">Pipeline</div>
                    <div class="training-item-value">{pipeline_text}</div>
                </div>
                <div class="training-item" style="grid-column: 1 / -1;">
                    <div class="training-item-label">Modeles compares</div>
                    <div class="training-item-value" style="font-size: 0.85rem; font-weight: 500;">{compared_text}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def render_navigation() -> str:
    with st.container():
        st.markdown('<div class="nav-wrapper">', unsafe_allow_html=True)
        selected = option_menu(
            None,
            ["Accueil", "Pokemon", "Sonar", "Fruits", "Documentation"],
            icons=["house", "controller", "activity", "diagram-3", "book"],
            menu_icon="cast",
            default_index=0,
            orientation="horizontal",
            styles={
                "container": {"padding": "0", "background-color": "white"},
                "icon": {"color": "#051937", "font-size": "18px"},
                "nav-link": {
                    "font-size": "15px",
                    "text-align": "center",
                    "margin": "0px",
                    "padding": "0.6rem 1rem",
                    "background-color": "white",
                    "color": "#2c3e50",
                    "border-radius": "10px",
                },
                "nav-link-selected": {
                    "background-color": "#051937",
                    "color": "white",
                },
            },
        )
        st.markdown('</div>', unsafe_allow_html=True)
    return selected



def render_kpi_cards(cards: list[dict[str, str]]) -> None:
    if not cards:
        return

    columns = st.columns(len(cards))
    for column, card in zip(columns, cards):
        with column:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-card-label">{card.get('label', '')}</div>
                    <div class="kpi-card-value">{card.get('value', '')}</div>
                    <div class="kpi-card-caption">{card.get('caption', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )



def render_badges() -> None:
    badge("streamlit", url="http://localhost:8501")
    badge("github", name="Manitriniaina2002/ML-M2")
    badge("pypi", name="streamlit-extras")
