from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_lottie import st_lottie

from ml_m2.application.dashboard import (
    get_pokemon_feature_columns,
    get_pokemon_metrics,
    get_pokemon_model_comparison,
    get_pokemon_training_info,
    get_sonar_metrics,
    get_sonar_training_info,
    list_artifact_status,
    predict_pokemon_win_rate,
    predict_sonar_cluster,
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
            <h1>□ ML-M2 Platform</h1>
            <p>Machine Learning Platform pour Prédictions Pokémon et Analyse Sonar</p>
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
                <h4>Dashboard de resultats</h4>
                <div class="result-panel-subtitle">Vue de synthese des modèles, des artefacts et des performances.</div>
                <div style="display:flex; gap:0.6rem; flex-wrap:wrap; margin-top:0.8rem;">
                    <span class="status-badge status-ready">Pokemon prete</span>
                    <span class="status-badge status-ready">Sonar prete</span>
                    <span class="status-badge" style="background: rgba(5, 25, 55, 0.12); color:#051937;">Charts interactifs</span>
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
        else:
            st.markdown(
                """
                <div class="result-panel" style="text-align:center; padding: 2rem 1rem;">
                    <h4>Animations et composants modernes</h4>
                    <div class="result-panel-subtitle">Lottie indisponible, interface de secours active.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="feature-item">
                <div class="feature-icon">▶</div>
                <div class="feature-title">Pokemon</div>
                <div class="feature-desc">Predire le taux de victoire base sur les statistiques</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="feature-item">
                <div class="feature-icon">◆</div>
                <div class="feature-title">Sonar</div>
                <div class="feature-desc">Analyser et classer les donnees acoustiques</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="feature-item">
                <div class="feature-icon">○</div>
                <div class="feature-title">Pipeline</div>
                <div class="feature-desc">Flux CI/CD complet vers Hugging Face</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### ◇ Etat de la Plateforme")

    artifact_cols = st.columns(2)
    for index, summary in enumerate(list_artifact_status()):
        with artifact_cols[index % 2]:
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

    st.markdown("### ◇ Profil d'entrainement des modeles")
    training_cols = st.columns(2)
    with training_cols[0]:
        try:
            render_training_profile("Pokemon - Supervise", get_pokemon_training_info())
        except FileNotFoundError:
            st.info("Modele Pokemon non charge.")
    with training_cols[1]:
        try:
            render_training_profile("Sonar - Non supervise", get_sonar_training_info())
        except FileNotFoundError:
            st.info("Modele Sonar non charge.")



def render_pokemon_tab() -> None:
    st.markdown(
        """
        <div class="section-title">
            <span class="section-icon">▶</span> Predicteur de Taux de Victoire Pokemon
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("Entrez les statistiques du Pokemon pour estimer son potentiel de victoire.")

    try:
        pokemon_training = get_pokemon_training_info()
        render_training_profile("Processus d'entrainement", pokemon_training)

        pokemon_metrics = get_pokemon_metrics()
        metric_kpis = st.columns(3)
        with metric_kpis[0]:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-card-label">Meilleur modele</div>
                    <div class="kpi-card-value">{pokemon_metrics.get('best_model', 'N/A')}</div>
                    <div class="kpi-card-caption">Gradient Boosting en tete</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metric_kpis[1]:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-card-label">R^2 validation</div>
                    <div class="kpi-card-value">{pokemon_metrics.get('validation_r2', 0):.3f}</div>
                    <div class="kpi-card-caption">Performance du meilleur modele</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metric_kpis[2]:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-card-label">Observations</div>
                    <div class="kpi-card-value">{pokemon_metrics.get('rows', 0)}</div>
                    <div class="kpi-card-caption">Lignes d'apprentissage</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        comparison = get_pokemon_model_comparison()
        if comparison:
            with st.expander("Comparaison des algorithmes (regression supervisee)"):
                st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)

        metric_cols = st.columns(2)
        with metric_cols[0]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Meilleur Modele</div>
                    <div class="metric-value">{pokemon_metrics.get('best_model', 'N/A')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metric_cols[1]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Precision R^2</div>
                    <div class="metric-value">{pokemon_metrics.get('validation_r2', 0):.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        render_kpi_cards(
            [
                {
                    "label": "Modele principal",
                    "value": pokemon_metrics.get("best_model", "N/A"),
                    "caption": "Meilleure performance sur validation",
                },
                {
                    "label": "Score R^2",
                    "value": f"{pokemon_metrics.get('validation_r2', 0):.3f}",
                    "caption": "Qualite de prediction du modele",
                },
                {
                    "label": "Taille jeu",
                    "value": f"{pokemon_metrics.get('rows', 0)}",
                    "caption": "Observations disponibles",
                },
            ]
        )
    except FileNotFoundError:
        st.error("Modele Pokemon non trouve. Executez d'abord: python scripts/train_pokemon_supervised.py")
        return

    comparison = get_pokemon_model_comparison()
    if comparison:
        comparison_df = pd.DataFrame(comparison)
        if not comparison_df.empty:
            comparison_df = comparison_df.iloc[:, :2].copy()
            comparison_df.columns = ["Modele", "Score_R2"]
            comparison_df["Score_R2"] = pd.to_numeric(comparison_df["Score_R2"], errors="coerce")
            comparison_df = comparison_df.dropna().sort_values("Score_R2", ascending=True)
            if not comparison_df.empty:
                st.markdown("#### Comparaison visuelle des modeles")
                st.markdown(
                    "<div class='result-panel'><h4>Performance comparative des algorithmes</h4><div class='result-panel-subtitle'>Chaque barre montre le score R^2 en validation.</div></div>",
                    unsafe_allow_html=True,
                )
                comparison_df["Score_R2"] = comparison_df["Score_R2"].astype(float)
                comparison_df = comparison_df.sort_values("Score_R2", ascending=False)
                fig = px.bar(
                    comparison_df,
                    x="Modele",
                    y="Score_R2",
                    color="Score_R2",
                    color_continuous_scale=["#d9e2f2", "#051937"],
                    text="Score_R2",
                    title=None,
                )
                fig.update_layout(
                    height=420,
                    margin=dict(l=20, r=20, t=20, b=20),
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    xaxis_title="",
                    yaxis_title="R^2 validation",
                    coloraxis_showscale=False,
                )
                fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    feature_columns = get_pokemon_feature_columns()
    st.markdown("#### Configuration du Pokemon")

    with st.form("pokemon_form"):
        columns = st.columns(3)
        values: dict[str, float] = {}
        for index, column_name in enumerate(feature_columns):
            container = columns[index % 3]
            with container:
                values[column_name] = st.number_input(
                    column_name.replace("_", " "),
                    min_value=0.0,
                    value=50.0,
                    step=1.0,
                )
        submitted = st.form_submit_button("Analyser", use_container_width=True)

    if submitted:
        try:
            sample = pd.DataFrame([[values[column] for column in feature_columns]], columns=feature_columns)
            prediction = predict_pokemon_win_rate(sample)
            percentage = prediction * 100
            if prediction >= 0.75:
                color = "#2ed573"
                recommendation = "Tres performant: ce Pokemon a un excellent potentiel"
            elif prediction >= 0.5:
                color = "#ffc107"
                recommendation = "Correct: potentiel modere selon l'adversaire"
            else:
                color = "#ff6b6b"
                recommendation = "Moins favorable: considerez une autre strategie"

            st.markdown(
                f"""
                <div class="card" style="border-left: 4px solid {color};">
                    <div style="text-align: center;">
                        <div style="font-size: 0.82rem; color: #7f8c8d; margin-bottom: 0.4rem;">Taux de Victoire Predit</div>
                        <div style="font-size: 2.3rem; font-weight: 800; color: {color}; margin-bottom: 0.75rem;">{percentage:.1f}%</div>
                        <div style="font-size: 1rem; color: #2c3e50;">{recommendation}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("#### Jauge de confiance")
            st.progress(min(max(prediction, 0.0), 1.0))

            stats_df = pd.DataFrame({
                "Statistique": feature_columns,
                "Valeur": [values[column] for column in feature_columns],
            }).set_index("Statistique")
            result_cols = st.columns([1, 1])
            with result_cols[0]:
                st.markdown(
                    f"<div class='result-panel'><h4>Resultat de prediction</h4><div class='result-panel-subtitle'>Lecture rapide du taux de victoire estime.</div><div style='font-size: 2rem; font-weight: 800; color: {color};'>{percentage:.1f}%</div></div>",
                    unsafe_allow_html=True,
                )
            with result_cols[1]:
                st.markdown(
                    f"<div class='result-panel'><h4>Conclusion du modele</h4><div class='result-panel-subtitle'>{recommendation}</div><div style='font-size: 1.15rem; font-weight: 700; color: #051937;'>Modele: {pokemon_metrics.get('best_model', 'N/A')}</div></div>",
                    unsafe_allow_html=True,
                )
            graph_cols = st.columns([1, 1])
            with graph_cols[0]:
                st.markdown("#### Visualisation des statistiques Pokemon")
                fig_stats = px.bar(
                    stats_df.reset_index(),
                    x="Statistique",
                    y="Valeur",
                    color="Valeur",
                    color_continuous_scale=["#d9e2f2", "#051937"],
                    text="Valeur",
                )
                fig_stats.update_layout(
                    height=420,
                    margin=dict(l=20, r=20, t=20, b=20),
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    xaxis_title="",
                    yaxis_title="Valeur",
                    coloraxis_showscale=False,
                )
                fig_stats.update_traces(texttemplate="%{text:.0f}", textposition="outside")
                st.plotly_chart(fig_stats, use_container_width=True)
            with graph_cols[1]:
                st.markdown("#### Vue simplifiee des attributs")
                kpi_stats = pd.DataFrame(
                    {
                        "Metrique": ["HP", "Attaque", "Defense", "Vitesse"],
                        "Valeur": [
                            values[feature_columns[0]],
                            values[feature_columns[1]],
                            values[feature_columns[2]],
                            values[feature_columns[5]],
                        ],
                    }
                ).set_index("Metrique")
                fig_kpi = px.line(kpi_stats.reset_index(), x="Metrique", y="Valeur", markers=True)
                fig_kpi.update_layout(
                    height=420,
                    margin=dict(l=20, r=20, t=20, b=20),
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    xaxis_title="",
                    yaxis_title="Valeur",
                )
                fig_kpi.update_traces(line=dict(color="#051937", width=3), marker=dict(size=10, color="#051937"))
                st.plotly_chart(fig_kpi, use_container_width=True)
        except FileNotFoundError as error:
            st.error(str(error))



def render_sonar_tab() -> None:
    st.markdown(
        """
        <div class="section-title">
            <span class="section-icon">◆</span> Analyseur de Donnees Sonar
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("Chargez une ligne Sonar (60 valeurs) ou utilisez l'exemple integre pour une prediction de cluster.")

    try:
        sonar_training = get_sonar_training_info()
        render_training_profile("Processus d'entrainement", sonar_training)

        sonar_metrics = get_sonar_metrics()
        sonar_kpis = st.columns(3)
        with sonar_kpis[0]:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-card-label">Composantes PCA</div>
                    <div class="kpi-card-value">{sonar_metrics.get('pca_components', 0)}</div>
                    <div class="kpi-card-caption">Reduction dimensionnelle</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with sonar_kpis[1]:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-card-label">Silhouette</div>
                    <div class="kpi-card-value">{sonar_metrics.get('silhouette', 0):.3f}</div>
                    <div class="kpi-card-caption">Separabilite des clusters</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with sonar_kpis[2]:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-card-label">Inertie</div>
                    <div class="kpi-card-value">{sonar_metrics.get('inertia', 0):.0f}</div>
                    <div class="kpi-card-caption">Compacite du partitionnement</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        metric_cols = st.columns(3)
        with metric_cols[0]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Observations</div>
                    <div class="metric-value">{sonar_metrics.get('rows', 0)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metric_cols[1]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Composantes PCA</div>
                    <div class="metric-value">{sonar_metrics.get('pca_components', 0)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metric_cols[2]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Score Silhouette</div>
                    <div class="metric-value">{sonar_metrics.get('silhouette', 0):.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        render_kpi_cards(
            [
                {
                    "label": "Clusters",
                    "value": f"{sonar_metrics.get('pca_components', 0)}",
                    "caption": "Composantes retenues par PCA",
                },
                {
                    "label": "Silhouette",
                    "value": f"{sonar_metrics.get('silhouette', 0):.3f}",
                    "caption": "Separabilite des clusters",
                },
                {
                    "label": "Inertie",
                    "value": f"{sonar_metrics.get('inertia', 0):.0f}",
                    "caption": "Compacite du partitionnement",
                },
            ]
        )

        metrics_df = pd.DataFrame(
            {
                "Metrique": ["Composantes PCA", "Silhouette x100", "Inertie / 1000"],
                "Valeur": [
                    float(sonar_metrics.get("pca_components", 0)),
                    float(sonar_metrics.get("silhouette", 0)) * 100,
                    float(sonar_metrics.get("inertia", 0)) / 1000,
                ],
            }
        ).set_index("Metrique")
        st.markdown("#### Vue graphique des resultats Sonar")
        chart_cols = st.columns([1, 1])
        with chart_cols[0]:
            fig_sonar_bar = px.bar(
                metrics_df.reset_index(),
                x="Metrique",
                y="Valeur",
                color="Valeur",
                color_continuous_scale=["#d9e2f2", "#051937"],
                text="Valeur",
            )
            fig_sonar_bar.update_layout(
                height=380,
                margin=dict(l=20, r=20, t=20, b=20),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_title="",
                yaxis_title="Valeur",
                coloraxis_showscale=False,
            )
            fig_sonar_bar.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            st.plotly_chart(fig_sonar_bar, use_container_width=True)
        with chart_cols[1]:
            fig_sonar_line = px.line(metrics_df.reset_index(), x="Metrique", y="Valeur", markers=True)
            fig_sonar_line.update_layout(
                height=380,
                margin=dict(l=20, r=20, t=20, b=20),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_title="",
                yaxis_title="Valeur",
            )
            fig_sonar_line.update_traces(line=dict(color="#051937", width=3), marker=dict(size=10, color="#051937"))
            st.plotly_chart(fig_sonar_line, use_container_width=True)
    except FileNotFoundError:
        st.error("Modele Sonar non trouve. Executez d'abord: python scripts/train_sonar_unsupervised.py")
        return

    st.markdown("#### Chargement des Donnees")
    uploaded_file = st.file_uploader("Importer un fichier CSV Sonar", type=["csv"])

    default_sample = [
        0.02, 0.0371, 0.0428, 0.0207, 0.0954, 0.0986, 0.1539, 0.1601, 0.3109, 0.2111,
        0.1609, 0.1582, 0.2238, 0.0645, 0.0660, 0.2273, 0.3100, 0.2999, 0.5078, 0.4797,
        0.5783, 0.5071, 0.4328, 0.5550, 0.6711, 0.6415, 0.7104, 0.8080, 0.6791, 0.3857,
        0.1307, 0.2604, 0.5121, 0.7547, 0.8537, 0.8507, 0.6692, 0.6097, 0.4943, 0.2744,
        0.0510, 0.2834, 0.2825, 0.4256, 0.2641, 0.1386, 0.1051, 0.1343, 0.0383, 0.0324,
        0.0232, 0.0027, 0.0065, 0.0159, 0.0072, 0.0167, 0.0180, 0.0084, 0.0090, 0.0032,
    ]

    if uploaded_file is not None:
        uploaded_df = pd.read_csv(uploaded_file, header=None)
        sample_df = uploaded_df.iloc[:, :60].apply(pd.to_numeric)
        st.success("Fichier charge avec succes")
    else:
        sample_df = pd.DataFrame([default_sample])
        st.info("Utilisation de l'exemple par defaut")

    spectral_df = pd.DataFrame(
        {
            "Canal": range(1, sample_df.shape[1] + 1),
            "Valeur": sample_df.iloc[0].astype(float).tolist(),
        }
    ).set_index("Canal")
    st.markdown("#### Profil spectral de la ligne Sonar")
    st.line_chart(spectral_df)

    if st.button("Analyser", use_container_width=True, key="sonar_predict"):
        try:
            cluster = predict_sonar_cluster(sample_df)
            cluster_kpi_cols = st.columns(3)
            with cluster_kpi_cols[0]:
                st.markdown(
                    "<div class='kpi-card'><div class='kpi-card-label'>Cluster</div><div class='kpi-card-value'>%s</div><div class='kpi-card-caption'>Classe predite</div></div>"
                    % cluster,
                    unsafe_allow_html=True,
                )
            with cluster_kpi_cols[1]:
                st.markdown(
                    "<div class='kpi-card'><div class='kpi-card-label'>Composantes PCA</div><div class='kpi-card-value'>%s</div><div class='kpi-card-caption'>Reduction dimensionnelle</div></div>"
                    % sonar_metrics.get('pca_components', 0),
                    unsafe_allow_html=True,
                )
            with cluster_kpi_cols[2]:
                st.markdown(
                    "<div class='kpi-card'><div class='kpi-card-label'>Silhouette</div><div class='kpi-card-value'>%.3f</div><div class='kpi-card-caption'>Qualite du regroupement</div></div>"
                    % sonar_metrics.get('silhouette', 0),
                    unsafe_allow_html=True,
                )
            st.markdown(
                f"""
                <div class="card" style="border-left: 4px solid #051937;">
                    <div style="text-align: center;">
                        <div style="font-size: 0.82rem; color: #7f8c8d; margin-bottom: 0.4rem;">Cluster Predit</div>
                        <div style="font-size: 2.3rem; font-weight: 800; color: #051937;">{cluster}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            distribution = pd.DataFrame({"Cluster": ["Prediction"], "Valeur": [cluster]})
            fig_cluster = px.bar(
                distribution,
                x="Cluster",
                y="Valeur",
                color="Valeur",
                color_continuous_scale=["#d9e2f2", "#051937"],
                text="Valeur",
            )
            fig_cluster.update_layout(
                height=280,
                margin=dict(l=20, r=20, t=20, b=20),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_title="",
                yaxis_title="Cluster",
                coloraxis_showscale=False,
            )
            fig_cluster.update_traces(texttemplate="%{text}", textposition="outside")
            st.plotly_chart(fig_cluster, use_container_width=True)
        except FileNotFoundError as error:
            st.error(str(error))



def render_info_tab() -> None:
    st.markdown(
        """
        <div class="section-title">
            <span class="section-icon">○</span> Documentation Technique
        </div>
        """,
        unsafe_allow_html=True,
    )

    doc_cols = st.columns(3)
    with doc_cols[0]:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-card-label">Dossier artefacts</div>
                <div class="kpi-card-value">artifacts/</div>
                <div class="kpi-card-caption">Chemin relatif du projet</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with doc_cols[1]:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-card-label">Pokemon</div>
                <div class="kpi-card-value">R^2 0.950</div>
                <div class="kpi-card-caption">Gradient Boosting</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with doc_cols[2]:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-card-label">Sonar</div>
                <div class="kpi-card-value">Silhouette 0.236</div>
                <div class="kpi-card-caption">PCA + KMeans</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Installation et lancement")
    install_cols = st.columns(2)
    with install_cols[0]:
        st.markdown(
            """
            <div class="result-panel">
                <h4>Pre-requis</h4>
                <div class="result-panel-subtitle">Installer les dependances avant le premier lancement.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.code("pip install -r requirements.txt", language="bash")
    with install_cols[1]:
        st.markdown(
            """
            <div class="result-panel">
                <h4>Execution</h4>
                <div class="result-panel-subtitle">Entrainement, verification puis ouverture de l'application.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.code(
            """python scripts/train_pokemon_supervised.py
python scripts/train_sonar_unsupervised.py
python scripts/smoke_test_artifacts.py
streamlit run app.py""",
            language="bash",
        )

    st.markdown("#### Architecture du projet")
    architecture_cols = st.columns(2)
    with architecture_cols[0]:
        st.markdown(
            """
            <div class="result-panel">
                <h4>Package source</h4>
                <div class="result-panel-subtitle">Modules metier et helpers reutilisables.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            - `src/ml_m2/domain/` : Entites metier et objets de domaine
            - `src/ml_m2/application/` : Cas d'usage et logique d'orchestration
            - `src/ml_m2/infrastructure/` : Acces aux artefacts et services externes
            - `src/ml_m2/presentation/streamlit/` : UI Streamlit et composants
            - `app.py` : Point d'entree minimal
            """
        )
    with architecture_cols[1]:
        st.markdown(
            """
            <div class="result-panel">
                <h4>Flux d'utilisation</h4>
                <div class="result-panel-subtitle">Entrainer, verifier, puis consulter les resultats dans l'interface.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            - Train Pokemon avec 7 attributs et comparaison de 9 modeles
            - Train Sonar avec StandardScaler + PCA + KMeans
            - Sauvegarde des artefacts dans le dossier relatif `artifacts/`
            - Validation rapide avec le script de smoke tests
            """
        )

    st.markdown("#### Modeles et sorties")
    model_cols = st.columns(2)
    with model_cols[0]:
        st.markdown(
            """
            <div class="result-panel">
                <h4>Pokemon</h4>
                <div class="result-panel-subtitle">Regression supervisee sur le taux de victoire.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            - Meilleur modele : Gradient Boosting
            - Metrique principale : R^2
            - Sortie : pourcentage de victoire estime
            """
        )
    with model_cols[1]:
        st.markdown(
            """
            <div class="result-panel">
                <h4>Sonar</h4>
                <div class="result-panel-subtitle">Clustering non supervise pour la classification de signaux.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            - Pipeline : StandardScaler -> PCA -> KMeans
            - Metrique : silhouette score
            - Sortie : cluster predit
            """
        )

    st.markdown("#### Emplacement des artefacts")
    st.code(ARTIFACT_RELATIVE_PATH, language="text")
