from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from streamlit_lottie import st_lottie

from ml_m2.application.dashboard import (
    explain_fruits_cluster,
    get_fruits_feature_columns,
    get_fruits_metrics,
    get_fruits_training_info,
    get_pokemon_feature_columns,
    get_pokemon_metrics,
    get_pokemon_model_comparison,
    get_pokemon_training_info,
    get_sonar_metrics,
    get_sonar_model_comparison,
    get_sonar_training_info,
    list_artifact_status,
    predict_fruits_cluster,
    predict_pokemon_win_rate,
    predict_sonar_label,
)
from ml_m2.presentation.streamlit.components import (
    load_lottieurl,
    render_badges,
    render_kpi_cards,
    render_training_profile,
)

ARTIFACT_RELATIVE_PATH = "artifacts/"


def render_landing_page() -> None:
    st.markdown(
        """
        <div class="header-section">
            <h1>ML-M2 Platform</h1>
            <p>Apprentissage supervise pour Pokemon et Sonar, apprentissage non supervise pour Fruits.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_badges()

    hero_cols = st.columns([1.2, 1])
    with hero_cols[0]:
        st.markdown(
            """
            <div class="result-panel">
                <h4>Tableau de bord ML</h4>
                <div class="result-panel-subtitle">Suivi des artefacts, des metriques et des predictions dans une interface unique.</div>
                <div style="display:flex; gap:0.6rem; flex-wrap:wrap; margin-top:0.8rem;">
                    <span class="status-badge status-ready">Pokemon supervise</span>
                    <span class="status-badge status-ready">Sonar supervise</span>
                    <span class="status-badge" style="background: rgba(5, 25, 55, 0.12); color:#051937;">Fruits non supervise</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hero_cols[1]:
        lottie_url = "https://assets2.lottiefiles.com/packages/lf20_j1adxtyb.json"
        lottie = load_lottieurl(lottie_url)
        if lottie:
            st_lottie(lottie, height=210, key="dashboard-hero-lottie")

    st.markdown("### Etat des artefacts")
    artifact_cols = st.columns(3)
    for index, summary in enumerate(list_artifact_status()):
        with artifact_cols[index % 3]:
            status_class = "status-ready" if summary.exists else "status-missing"
            status_text = "Pret" if summary.exists else "Manquant"
            st.markdown(
                f"""
                <div class="card">
                    <div style="display: flex; justify-content: space-between; align-items: center; gap: 1rem;">
                        <span style="font-weight: 700; font-size: 1.05rem;">{summary.name}</span>
                        <span class="status-badge {status_class}">{status_text}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_pokemon_tab() -> None:
    st.markdown("## Pokemon - Regression supervisee")

    try:
        pokemon_training = get_pokemon_training_info()
        pokemon_metrics = get_pokemon_metrics()
        render_training_profile("Processus d'entrainement", pokemon_training)

        render_kpi_cards(
            [
                {
                    "label": "Meilleur modele",
                    "value": pokemon_metrics.get("best_model", "N/A"),
                    "caption": "Selectionne sur validation",
                },
                {
                    "label": "R2 validation",
                    "value": f"{pokemon_metrics.get('validation_r2', 0):.3f}",
                    "caption": "Qualite de prediction",
                },
                {
                    "label": "Lignes",
                    "value": f"{pokemon_metrics.get('rows', 0)}",
                    "caption": "Jeu d'apprentissage",
                },
            ]
        )
    except FileNotFoundError:
        st.error("Modele Pokemon non trouve. Executez: python scripts/train_pokemon_supervised.py")
        return

    comparison = get_pokemon_model_comparison()
    if comparison:
        comparison_df = pd.DataFrame(comparison)
        if not comparison_df.empty:
            comparison_df = comparison_df.iloc[:, :2].copy()
            comparison_df.columns = ["Modele", "Score_R2"]
            comparison_df["Score_R2"] = pd.to_numeric(comparison_df["Score_R2"], errors="coerce")
            comparison_df = comparison_df.dropna().sort_values("Score_R2", ascending=False)
            fig = px.bar(
                comparison_df,
                x="Modele",
                y="Score_R2",
                color="Score_R2",
                color_continuous_scale=["#d9e2f2", "#051937"],
                text="Score_R2",
            )
            fig.update_layout(height=360, coloraxis_showscale=False)
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            st.plotly_chart(fig, width="stretch")

    feature_columns = get_pokemon_feature_columns()
    st.markdown("### Saisie des attributs")
    with st.form("pokemon_form"):
        columns = st.columns(3)
        values: dict[str, float] = {}
        for index, column_name in enumerate(feature_columns):
            with columns[index % 3]:
                values[column_name] = st.number_input(
                    column_name.replace("_", " "),
                    min_value=0.0,
                    value=50.0,
                    step=1.0,
                )
        submitted = st.form_submit_button("Predire le taux de victoire")

    if submitted:
        sample = pd.DataFrame([[values[col] for col in feature_columns]], columns=feature_columns)
        prediction = predict_pokemon_win_rate(sample)
        st.success(f"Taux de victoire predit: {prediction * 100:.1f}%")


def render_sonar_tab() -> None:
    st.markdown("## Sonar - Classification supervisee")

    try:
        sonar_training = get_sonar_training_info()
        sonar_metrics = get_sonar_metrics()
        render_training_profile("Processus d'entrainement", sonar_training)

        render_kpi_cards(
            [
                {
                    "label": "Meilleur modele",
                    "value": sonar_metrics.get("best_model", "N/A"),
                    "caption": "Comparaison multi-classifieurs",
                },
                {
                    "label": "Accuracy",
                    "value": f"{sonar_metrics.get('validation_accuracy', 0):.3f}",
                    "caption": "Validation supervisee",
                },
                {
                    "label": "F1",
                    "value": f"{sonar_metrics.get('validation_f1', 0):.3f}",
                    "caption": "Classe positive: Mine (M)",
                },
            ]
        )
    except FileNotFoundError:
        st.error("Modele Sonar non trouve. Executez: python scripts/train_sonar_supervised.py")
        return

    comparison = get_sonar_model_comparison()
    if comparison:
        comparison_df = pd.DataFrame(comparison)
        numeric_cols = [col for col in ["Accuracy", "F1"] if col in comparison_df.columns]
        if not comparison_df.empty and numeric_cols:
            comparison_long = comparison_df.melt(
                id_vars=["Modele"],
                value_vars=numeric_cols,
                var_name="Metrique",
                value_name="Score",
            )
            fig = px.bar(
                comparison_long,
                x="Modele",
                y="Score",
                color="Metrique",
                barmode="group",
                color_discrete_sequence=["#051937", "#7f8c8d"],
            )
            fig.update_layout(height=360)
            st.plotly_chart(fig, width="stretch")

    st.markdown("### Chargement d'un echantillon Sonar")
    uploaded_file = st.file_uploader("Importer un fichier CSV Sonar (60 colonnes)", type=["csv"])

    default_sample = [
        0.02, 0.0371, 0.0428, 0.0207, 0.0954, 0.0986, 0.1539, 0.1601, 0.3109, 0.2111,
        0.1609, 0.1582, 0.2238, 0.0645, 0.0660, 0.2273, 0.3100, 0.2999, 0.5078, 0.4797,
        0.5783, 0.5071, 0.4328, 0.5550, 0.6711, 0.6415, 0.7104, 0.8080, 0.6791, 0.3857,
        0.1307, 0.2604, 0.5121, 0.7547, 0.8537, 0.8507, 0.6692, 0.6097, 0.4943, 0.2744,
        0.0510, 0.2834, 0.2825, 0.4256, 0.2641, 0.1386, 0.1051, 0.1343, 0.0383, 0.0324,
        0.0232, 0.0027, 0.0065, 0.0159, 0.0072, 0.0167, 0.0180, 0.0084, 0.0090, 0.0032,
    ]

    if uploaded_file is not None:
        sample_df = pd.read_csv(uploaded_file, header=None).iloc[:, :60].apply(pd.to_numeric)
        st.success("Fichier Sonar charge")
    else:
        sample_df = pd.DataFrame([default_sample])
        st.info("Exemple Sonar par defaut utilise")

    if st.button("Predire classe Sonar"):
        label = predict_sonar_label(sample_df)
        class_name = "Mine" if label == "M" else "Rock"
        st.success(f"Classe predite: {label} ({class_name})")


def render_fruits_tab() -> None:
    st.markdown("## Fruits - Clustering non supervise")

    try:
        fruits_training = get_fruits_training_info()
        fruits_metrics = get_fruits_metrics()
        render_training_profile("Processus d'entrainement", fruits_training)

        render_kpi_cards(
            [
                {
                    "label": "Clusters",
                    "value": f"{fruits_metrics.get('n_clusters', 0)}",
                    "caption": "Selection automatique via silhouette",
                },
                {
                    "label": "Silhouette",
                    "value": f"{fruits_metrics.get('silhouette', 0):.3f}",
                    "caption": "Qualite de separation",
                },
                {
                    "label": "Inertie",
                    "value": f"{fruits_metrics.get('inertia', 0):.1f}",
                    "caption": "Compacite des groupes",
                },
            ]
        )
    except FileNotFoundError:
        st.error("Modele Fruits non trouve. Executez: python scripts/train_fruits_unsupervised.py")
        return

    feature_columns = get_fruits_feature_columns() or ["feature_1", "feature_2"]
    st.markdown("### Predire le cluster d'un point")
    col1, col2 = st.columns(2)
    with col1:
        x_value = st.number_input(feature_columns[0], value=22.0, step=0.1)
    with col2:
        y_value = st.number_input(feature_columns[1], value=11.0, step=0.1)

    if st.button("Predire cluster Fruits"):
        sample = pd.DataFrame([[x_value, y_value]], columns=feature_columns)
        cluster = predict_fruits_cluster(sample)
        st.success(f"Cluster predit: {cluster}")

        try:
            explanation = explain_fruits_cluster(sample)
        except Exception as error:
            st.info(f"XAI SHAP indisponible: {error}")
            return

        st.markdown("### XAI avec SHAP")
        st.caption(
            "Attribution locale des variables qui poussent le point vers le cluster prédit par le modèle non supervisé."
        )
        st.caption(f"Score de proximité au centroïde: {explanation['proximity_score']:.3f}")
        contributions = explanation["contributions"].copy()
        contributions["direction"] = contributions["shap_value"].apply(
            lambda value: "Favorise le cluster" if value >= 0 else "Eloigne du cluster"
        )

        top_contributions = contributions.reindex(contributions["shap_value"].abs().sort_values(ascending=False).index).head(2)
        top_cards = st.columns(len(top_contributions))
        for column, (_, row) in zip(top_cards, top_contributions.iterrows()):
            with column:
                st.metric(
                    label=row["feature"],
                    value=f"{row['shap_value']:+.3f}",
                    delta=row["direction"],
                )

        display_columns = ["feature", "value", "shap_value", "direction"]
        st.dataframe(contributions[display_columns].sort_values("shap_value", ascending=False), hide_index=True)

        ordered = contributions.sort_values("shap_value")
        waterfall_labels = ["Base SHAP", *ordered["feature"].tolist(), "Proximite finale"]
        waterfall_measures = ["absolute", *(["relative"] * len(ordered)), "total"]
        waterfall_values = [explanation["base_value"], *ordered["shap_value"].tolist(), explanation["proximity_score"]]

        fig = go.Figure(
            go.Waterfall(
                name="SHAP",
                orientation="v",
                measure=waterfall_measures,
                x=waterfall_labels,
                y=waterfall_values,
                connector={"line": {"color": "#7f8c8d", "width": 1.5}},
                increasing={"marker": {"color": "#2ecc71"}},
                decreasing={"marker": {"color": "#e74c3c"}},
                totals={"marker": {"color": "#051937"}},
                text=[f"{value:+.3f}" for value in waterfall_values],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_layout(
            height=380,
            xaxis_title="Etapes de la contribution locale",
            yaxis_title="Score de proximité",
            showlegend=False,
            margin={"l": 30, "r": 20, "t": 20, "b": 60},
        )
        st.plotly_chart(fig, width="stretch")


def render_info_tab() -> None:
    st.markdown("## Documentation technique")

    st.markdown("### Commandes")
    st.code(
        """python scripts/train_pokemon_supervised.py
python scripts/train_sonar_supervised.py
python scripts/train_fruits_unsupervised.py
python scripts/smoke_test_artifacts.py
streamlit run app.py""",
        language="bash",
    )

    st.markdown("### Artefacts")
    st.code(ARTIFACT_RELATIVE_PATH, language="text")

    st.markdown(
        """
- Pokemon: regression supervisee pour le taux de victoire.
- Sonar: classification supervisee (R/M).
- Fruits: clustering non supervise sur deux variables numeriques avec XAI locale SHAP.
"""
    )
