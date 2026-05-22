from pathlib import Path
import tempfile
import streamlit as st
import pandas as pd
import joblib
from hf_space import ui
from scripts.train_sonar_unsupervised import train as train_sonar_unsupervised

ROOT = Path(__file__).resolve().parents[1]
MODELE_DIR = ROOT / "modele"
CACHE_DIR = Path(tempfile.gettempdir()) / "ml-m2-runtime" / "sonar"


def _load_sonar_models():
    k = CACHE_DIR / "sonar_kmeans.pkl"
    p = CACHE_DIR / "sonar_pca.pkl"
    s = CACHE_DIR / "sonar_scaler.pkl"
    if k.exists() and p.exists() and s.exists():
        try:
            return joblib.load(k), joblib.load(p), joblib.load(s)
        except Exception:
            pass

    k = MODELE_DIR / "sonar_kmeans.pkl"
    p = MODELE_DIR / "sonar_pca.pkl"
    s = MODELE_DIR / "sonar_scaler.pkl"
    if k.exists() and p.exists() and s.exists():
        try:
            return joblib.load(k), joblib.load(p), joblib.load(s)
        except Exception:
            pass

    try:
        train_sonar_unsupervised(
            data_dir=ROOT / "data",
            output_dir=CACHE_DIR,
            n_clusters=2,
            random_state=42,
            auto_k=False,
            k_min=2,
            k_max=6,
        )
    except Exception:
        return None, None, None

    try:
        return (
            joblib.load(CACHE_DIR / "sonar_kmeans.pkl"),
            joblib.load(CACHE_DIR / "sonar_pca.pkl"),
            joblib.load(CACHE_DIR / "sonar_scaler.pkl"),
        )
    except Exception:
        return None, None, None


def main():
    st.set_page_config(page_title="Sonar", layout="wide")
    ui.inject_global_styles()
    right = ui.icon_html("sonar", "Sonar", size=18)
    ui.render_header(
        '<i class="fas fa-wave-square"></i> Sonar — Clustering non supervisé',
        "Explorez l'apprentissage non supervisé : clustering K-means et visualisation PCA.",
        right_html=right,
        show_logo=False,
    )

    ui.page_card_start()

    with st.spinner("Chargement du modèle Sonar..."):
        kmeans, pca, scaler = _load_sonar_models()
    status_text = "<i class='fas fa-check-circle'></i> Modèles chargés" if kmeans is not None else "<i class='fas fa-circle-exclamation'></i> Modèles absents"
    st.markdown(f"<div class='inline-flex rounded-full bg-violet-50 px-3 py-1 text-sm font-medium text-violet-700 ring-1 ring-violet-100'>{status_text}</div>", unsafe_allow_html=True)

    if kmeans is None:
        st.warning("Modèles Sonar introuvables. Exécutez `scripts/train_sonar_unsupervised.py`.")

    # PCA visualization section
    pca_candidates = [CACHE_DIR / "sonar_pca_clusters.png", MODELE_DIR / "sonar_pca_clusters.png"]
    pca_plot = next((path for path in pca_candidates if path.exists()), None)
    if pca_plot is not None:
        st.markdown("<div style='margin: 24px 0; border-top: 1px solid #e2e8f0;'></div>", unsafe_allow_html=True)
        with st.expander("<i class='fas fa-chart-area'></i> Voir la visualisation PCA", expanded=False):
            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(str(pca_plot), use_column_width=True)
            with col2:
                st.markdown(
                    "<p style='font-size: 14px; color: #6b7280; line-height: 1.6;'><b>Visualisation PCA</b> — les données projetées en 2D colorées par cluster K-means.</p>", unsafe_allow_html=True
                )

    st.markdown("<div style='margin: 24px 0;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='font-size: 20px; font-weight: 700; margin: 0 0 12px 0;'><i class='fas fa-file-upload'></i> Upload & Clustering</h3>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size: 14px; color: #6b7280; margin: 0 0 12px 0;'>Uploadez un fichier CSV Sonar pour appliquer le clustering K-means et visualiser les résultats.</p>", unsafe_allow_html=True
    )

    uploaded = st.file_uploader("Uploader un CSV Sonar (no header)", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded, header=None)
            # drop last col if non-numeric labels
            if not pd.api.types.is_numeric_dtype(df.iloc[:, -1].dtype):
                features = df.iloc[:, :-1]
            else:
                features = df
            features = features.apply(pd.to_numeric, errors="coerce").dropna()
            X = features.values
            if kmeans is None:
                st.error("Modèles Sonar non chargés — impossible de clusteriser.")
            else:
                Xs = scaler.transform(X)
                labs = kmeans.predict(Xs)
                Xp = pca.transform(Xs)
                dfout = pd.DataFrame({"pc1": Xp[:, 0], "pc2": Xp[:, 1], "cluster": labs})
                st.dataframe(dfout.head())
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots()
                ax.scatter(dfout["pc1"], dfout["pc2"], c=dfout["cluster"], cmap="tab10", alpha=0.8)
                ax.set_xlabel("PC1")
                ax.set_ylabel("PC2")
                ax.set_title("Sonar PCA clusters (upload)")
                st.pyplot(fig)
        except Exception as e:
            st.error(f"Erreur lecture CSV: {e}")

    ui.page_card_end()


if __name__ == "__main__":
    main()
