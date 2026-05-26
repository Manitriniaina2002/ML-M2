from pathlib import Path

import pandas as pd
import streamlit as st

from scripts._bootstrap import ensure_src_on_path


ensure_src_on_path()

import ml_m2.hf_artifacts  # noqa: E402
from ml_m2.paths import ARTIFACT_DIR  # noqa: E402

from ml_m2.web import (  # noqa: E402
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


st.set_page_config(
    page_title="ML-M2 Platform",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading models from Hugging Face…")
def _load_production_models() -> None:
    ml_m2.hf_artifacts.ensure_artifacts_from_hub()


_load_production_models()


st.markdown(
    """
    <style>
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f5f7fa 0%, #e9ecef 100%);
        color: #2c3e50;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
    }
    
    .block-container {
        max-width: 1400px;
        padding: 2.5rem 2rem;
    }
    
    .header-section {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 3rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 3rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.15);
    }
    
    .header-section h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
    }
    
    .header-section p {
        font-size: 1.1rem;
        opacity: 0.95;
        font-weight: 300;
    }
    
    .card {
        background: white;
        border-radius: 12px;
        padding: 1.8rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(0, 0, 0, 0.06);
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
        transition: all 0.3s ease;
    }
    
    .card:hover {
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
        transform: translateY(-2px);
    }
    
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid rgba(0, 0, 0, 0.06);
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #7f8c8d;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    
    .status-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.3px;
    }
    
    .status-ready {
        background: rgba(46, 213, 115, 0.15);
        color: #2ed573;
    }
    
    .status-missing {
        background: rgba(255, 107, 107, 0.15);
        color: #ff6b6b;
    }
    
    .icon-text {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        font-size: 1.1rem;
        margin-bottom: 1rem;
    }
    
    .icon {
        font-size: 1.5rem;
        width: 32px;
        height: 32px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #667eea;
    }
    
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 1.5rem;
        margin-bottom: 2rem;
    }
    
    .feature-item {
        background: white;
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        border: 1px solid rgba(0, 0, 0, 0.06);
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
    }
    
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
        color: #667eea;
    }
    
    .feature-title {
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        color: #2c3e50;
    }
    
    .feature-desc {
        font-size: 0.95rem;
        color: #7f8c8d;
        line-height: 1.5;
    }
    
    .section-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 1.5rem;
        color: #2c3e50;
        display: flex;
        align-items: center;
        gap: 0.8rem;
    }
    
    .section-icon {
        font-size: 1.8rem;
        color: #667eea;
    }
    
    [data-testid="stTabs"] [role="tablist"] {
        border-bottom: 2px solid #e9ecef;
    }
    
    [data-testid="stTabs"] [role="tab"] {
        color: #7f8c8d;
        font-weight: 600;
        padding: 1rem 1.5rem;
    }
    
    [data-testid="stTabs"] [aria-selected="true"] {
        color: #667eea;
        border-bottom: 3px solid #667eea;
    }
    
    .training-panel {
        background: linear-gradient(135deg, #f8f9ff 0%, #ffffff 100%);
        border-radius: 12px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(102, 126, 234, 0.2);
    }
    
    .training-panel h4 {
        margin: 0 0 1rem 0;
        color: #2c3e50;
        font-size: 1.1rem;
    }
    
    .training-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1rem;
    }
    
    .training-item {
        background: white;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        border: 1px solid rgba(0, 0, 0, 0.06);
    }
    
    .training-item-label {
        font-size: 0.75rem;
        color: #7f8c8d;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    
    .training-item-value {
        font-size: 1rem;
        font-weight: 700;
        color: #667eea;
    }
    
    .training-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }
    
    .badge-supervised {
        background: rgba(102, 126, 234, 0.15);
        color: #667eea;
    }
    
    .badge-unsupervised {
        background: rgba(118, 75, 162, 0.15);
        color: #764ba2;
    }
    
    .badge-regression {
        background: rgba(46, 213, 115, 0.15);
        color: #27ae60;
    }
    
    .badge-clustering {
        background: rgba(255, 159, 67, 0.15);
        color: #e67e22;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_training_profile(title: str, training: dict, *, extra_html: str = "") -> None:
    paradigm = training.get("learning_paradigm", "")
    task = training.get("task_type", "")
    paradigm_badge = "badge-supervised" if paradigm == "supervised" else "badge-unsupervised"
    task_badge = "badge-regression" if task == "regression" else "badge-clustering"

    pipeline_steps = training.get("pipeline_steps", [])
    pipeline_html = ""
    if pipeline_steps:
        steps = " → ".join(pipeline_steps)
        pipeline_html = f"""
        <div class="training-item" style="grid-column: 1 / -1;">
            <div class="training-item-label">Pipeline</div>
            <div class="training-item-value" style="font-size: 0.9rem;">{steps}</div>
        </div>
        """

    models_compared = training.get("models_compared", [])
    compared_html = ""
    if models_compared:
        compared_html = f"""
        <div class="training-item" style="grid-column: 1 / -1;">
            <div class="training-item-label">Modèles comparés (régression)</div>
            <div class="training-item-value" style="font-size: 0.85rem; font-weight: 500; color: #2c3e50;">
                {", ".join(models_compared)}
            </div>
        </div>
        """

    st.markdown(
        f"""
        <div class="training-panel">
            <h4>{title}</h4>
            <div style="margin-bottom: 1rem;">
                <span class="training-badge {paradigm_badge}">{training.get("learning_paradigm_label", paradigm)}</span>
                <span class="training-badge {task_badge}">{training.get("task_type_label", task)}</span>
            </div>
            <div class="training-grid">
                <div class="training-item">
                    <div class="training-item-label">Type de tâche</div>
                    <div class="training-item-value">{training.get("task_type_label", "—")}</div>
                </div>
                <div class="training-item">
                    <div class="training-item-label">Paradigme</div>
                    <div class="training-item-value">{training.get("learning_paradigm_label", "—")}</div>
                </div>
                <div class="training-item">
                    <div class="training-item-label">Algorithme retenu</div>
                    <div class="training-item-value">{training.get("algorithm", "—")}</div>
                </div>
                <div class="training-item">
                    <div class="training-item-label">Métrique d'évaluation</div>
                    <div class="training-item-value">{training.get("evaluation_metric", "—")}</div>
                </div>
                {pipeline_html}
                {compared_html}
                {extra_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing_page():
    st.markdown(
        """
        <div class="header-section">
            <h1>▣ ML-M2 Platform</h1>
            <p>Machine Learning Platform pour Prédictions Pokémon et Analyse Sonar</p>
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
                <div class="feature-title">Pokémon</div>
                <div class="feature-desc">Prédire le taux de victoire basé sur les statistiques</div>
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
                <div class="feature-desc">Analyser et classer les données acoustiques</div>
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
    
    st.markdown("### ◇ État de la Plateforme")
    
    artifact_cols = st.columns(2)
    for index, summary in enumerate(list_artifact_status()):
        with artifact_cols[index % 2]:
            status_class = "status-ready" if summary.exists else "status-missing"
            status_text = "Prêt" if summary.exists else "Manquant"
            st.markdown(
                f"""
                <div class="card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-weight: 600; font-size: 1.1rem;">{summary.name}</span>
                        <span class="status-badge {status_class}">{status_text}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### ◇ Profil d'entraînement des modèles")

    training_cols = st.columns(2)
    with training_cols[0]:
        try:
            pokemon_training = get_pokemon_training_info()
            render_training_profile("Pokémon — Supervisé", pokemon_training)
        except FileNotFoundError:
            st.info("Modèle Pokémon non chargé.")
    with training_cols[1]:
        try:
            sonar_training = get_sonar_training_info()
            render_training_profile("Sonar — Non supervisé", sonar_training)
        except FileNotFoundError:
            st.info("Modèle Sonar non chargé.")


def render_pokemon_tab():
    st.markdown(
        """
        <div class="section-title">
            <span class="section-icon">▶</span> Prédicteur de Taux de Victoire Pokémon
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("Entrez les statistiques du Pokémon pour estimer son potentiel de victoire.")

    try:
        pokemon_training = get_pokemon_training_info()
        target_extra = ""
        if pokemon_training.get("target_description"):
            target_extra = f"""
                <div class="training-item">
                    <div class="training-item-label">Cible</div>
                    <div class="training-item-value" style="font-size: 0.9rem;">{pokemon_training["target_description"]}</div>
                </div>
                <div class="training-item">
                    <div class="training-item-label">Découpage</div>
                    <div class="training-item-value" style="font-size: 0.9rem;">{pokemon_training.get("train_test_split", "—")}</div>
                </div>
            """
        render_training_profile(
            "Processus d'entraînement",
            pokemon_training,
            extra_html=target_extra,
        )

        pokemon_metrics = get_pokemon_metrics()
        comparison = get_pokemon_model_comparison()
        if comparison:
            with st.expander("Comparaison des algorithmes (régression supervisée)"):
                st.dataframe(
                    pd.DataFrame(comparison),
                    use_container_width=True,
                    hide_index=True,
                )

        metrics_cols = st.columns(2)
        with metrics_cols[0]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Meilleur Modèle</div>
                    <div class="metric-value" style="color: #667eea;">{pokemon_metrics.get('best_model', 'N/A')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metrics_cols[1]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Précision R²</div>
                    <div class="metric-value" style="color: #667eea;">{pokemon_metrics.get('validation_r2', 0):.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    except FileNotFoundError:
        st.error("Modèle Pokémon non trouvé. Exécutez d'abord: `python scripts/train_pokemon_supervised.py`")
        return

    feature_columns = [
        "POINTS_DE_VIE",
        "NIVEAU_ATTAQUE",
        "NIVEAU_DEFENSE",
        "NIVEAU_ATTAQUE_SPECIALE",
        "NIVEAU_DEFENSE_SPECIALE",
        "VITESSE",
        "GENERATION",
    ]

    st.markdown("#### Configuration du Pokémon")
    
    with st.form("pokemon_form"):
        col1, col2, col3 = st.columns(3)
        values = {}
        for index, column in enumerate(feature_columns):
            container = [col1, col2, col3][index % 3]
            with container:
                values[column] = st.number_input(
                    column.replace("_", " "),
                    min_value=0.0,
                    value=50.0,
                    step=1.0,
                )

        col_submit, col_space = st.columns([1, 4])
        with col_submit:
            submitted = st.form_submit_button("→ Analyser", use_container_width=True)

    if submitted:
        try:
            sample = pd.DataFrame([[values[column] for column in feature_columns]], columns=feature_columns)
            prediction = predict_pokemon_win_rate(sample)
            
            percentage = prediction * 100
            
            if prediction >= 0.75:
                color = "#2ed573"
                recommendation = "Très performant : ce Pokémon a un excellent potentiel"
            elif prediction >= 0.5:
                color = "#ffc107"
                recommendation = "Correct : potentiel modéré selon l'adversaire"
            else:
                color = "#ff6b6b"
                recommendation = "Moins favorable : considérez une autre stratégie"
            
            st.markdown(
                f"""
                <div class="card" style="border-left: 4px solid {color};">
                    <div style="text-align: center;">
                        <div style="font-size: 0.85rem; color: #7f8c8d; margin-bottom: 0.5rem;">Taux de Victoire Prédit</div>
                        <div style="font-size: 2.5rem; font-weight: 700; color: {color}; margin-bottom: 1rem;">{percentage:.1f}%</div>
                        <div style="font-size: 1rem; color: #2c3e50;">{recommendation}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except FileNotFoundError as error:
            st.error(str(error))


def render_sonar_tab():
    st.markdown(
        """
        <div class="section-title">
            <span class="section-icon">◆</span> Analyseur de Données Sonar
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("Chargez une ligne Sonar (60 valeurs) ou utilisez l'exemple intégré pour une prédiction de cluster.")

    try:
        sonar_training = get_sonar_training_info()
        clusters_extra = f"""
            <div class="training-item">
                <div class="training-item-label">Nombre de clusters</div>
                <div class="training-item-value">{sonar_training.get("n_clusters", 2)}</div>
            </div>
            <div class="training-item">
                <div class="training-item-label">Variables d'entrée</div>
                <div class="training-item-value">{sonar_training.get("feature_count", 60)}</div>
            </div>
        """
        render_training_profile(
            "Processus d'entraînement",
            sonar_training,
            extra_html=clusters_extra,
        )

        sonar_metrics = get_sonar_metrics()
        
        metrics_cols = st.columns(3)
        with metrics_cols[0]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Observations</div>
                    <div class="metric-value" style="color: #667eea;">{sonar_metrics.get('rows', 0)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metrics_cols[1]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Composantes PCA</div>
                    <div class="metric-value" style="color: #667eea;">{sonar_metrics.get('pca_components', 0)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with metrics_cols[2]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Score Silhouette</div>
                    <div class="metric-value" style="color: #667eea;">{sonar_metrics.get('silhouette', 0):.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    except FileNotFoundError:
        st.error("Modèle Sonar non trouvé. Exécutez d'abord: `python scripts/train_sonar_unsupervised.py`")
        return

    st.markdown("#### Chargement des Données")
    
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
        st.success("Fichier chargé avec succès")
    else:
        sample_df = pd.DataFrame([default_sample])
        st.info("Utilisation de l'exemple par défaut")

    if st.button("→ Analyser", use_container_width=True, key="sonar_predict"):
        try:
            cluster = predict_sonar_cluster(sample_df)
            
            st.markdown(
                f"""
                <div class="card" style="border-left: 4px solid #667eea;">
                    <div style="text-align: center;">
                        <div style="font-size: 0.85rem; color: #7f8c8d; margin-bottom: 0.5rem;">Cluster Prédit</div>
                        <div style="font-size: 2.5rem; font-weight: 700; color: #667eea;">{cluster}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except FileNotFoundError as error:
            st.error(str(error))


def render_info_tab():
    st.markdown(
        """
        <div class="section-title">
            <span class="section-icon">○</span> Documentation Technique
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Installation et Lancement")
    
    st.code(
        """# Installer les dépendances
pip install -r requirements.txt

# Entraîner les modèles
python scripts/train_pokemon_supervised.py
python scripts/train_sonar_unsupervised.py

# Lancer l'interface web
streamlit run app.py""",
        language="bash",
    )

    st.markdown("#### Architecture")
    
    st.markdown(
        """
        - **src/ml_m2/paths.py** : Configuration centralisée des chemins
        - **src/ml_m2/pokemon.py** : Pipeline Pokémon (régression)
        - **src/ml_m2/sonar.py** : Pipeline Sonar (clustering)
        - **src/ml_m2/web.py** : Helpers pour l'interface web
        - **app.py** : Interface Streamlit
        """
    )

    st.markdown("#### Modèles")
    
    st.markdown(
        f"""
        - **Pokémon** : Prédire le taux de victoire (regression)
            - Modèle best-performing : Gradient Boosting
            - Caractéristiques : 7 stats de base
        - **Sonar** : Clustering avec PCA + KMeans
            - Composantes : ~30 (95% variance expliquée)
            - Clusters : 2
        
        Dossier artefacts : `{ARTIFACT_DIR}`
        """
    )


if __name__ == "__main__":
    page = st.sidebar.radio(
        "Navigation",
        ["Accueil", "Pokémon", "Sonar", "Documentation"],
        label_visibility="collapsed",
    )

    if page == "Accueil":
        render_landing_page()
    elif page == "Pokémon":
        render_pokemon_tab()
    elif page == "Sonar":
        render_sonar_tab()
    elif page == "Documentation":
        render_info_tab()
