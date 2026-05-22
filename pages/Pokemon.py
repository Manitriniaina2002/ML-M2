from pathlib import Path
import tempfile
import sys
import joblib
import numpy as np
import streamlit as st
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
# Ensure repository root is on sys.path so top-level modules (e.g. `scripts`) can be imported
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hf_space import ui
from hf_space.pokemon_training import train as train_pokemon_supervised
MODELE_DIR = ROOT / "modele"
CACHE_DIR = Path(tempfile.gettempdir()) / "ml-m2-runtime" / "pokemon"


def _load_pipeline():
    candidates = [
        CACHE_DIR / "pokemon_supervised.pkl",
        ROOT / "hf_space" / "modele_pokemon.mod",
        MODELE_DIR / "modele_pokemon.mod",
        MODELE_DIR / "pokemon_best_model_pipeline.pkl",
        MODELE_DIR / "pokemon_supervised.pkl",
    ]
    for c in candidates:
        if c.exists():
            try:
                return joblib.load(c), str(c)
            except Exception:
                continue
    try:
        train_pokemon_supervised(
            data_dir=ROOT / "data" / "Pokedex",
            output_dir=CACHE_DIR,
            target_col="TYPE_1",
            test_size=0.2,
            random_state=42,
        )
    except Exception:
        return None, None

    cache_model = CACHE_DIR / "pokemon_supervised.pkl"
    if cache_model.exists():
        try:
            return joblib.load(cache_model), str(cache_model)
        except Exception:
            return None, None

    return None, None


def _predict_with_model(model_obj, X: pd.DataFrame):
    if isinstance(model_obj, dict) and "model" in model_obj and "scaler" in model_obj:
        X_scaled = model_obj["scaler"].transform(X)
        return model_obj["model"].predict(X_scaled)
    return model_obj.predict(X)


def _predict_proba_with_model(model_obj, X: pd.DataFrame):
    if isinstance(model_obj, dict) and "model" in model_obj and "scaler" in model_obj:
        model = model_obj["model"]
        if not hasattr(model, "predict_proba"):
            return None
        X_scaled = model_obj["scaler"].transform(X)
        return model.predict_proba(X_scaled)

    if hasattr(model_obj, "predict_proba"):
        return model_obj.predict_proba(X)
    return None


def _load_feature_names():
    candidates = [CACHE_DIR / "pokemon_feature_names.json", MODELE_DIR / "pokemon_feature_names.json"]
    for p in candidates:
        if p.exists():
            try:
                import json

                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
    return None


def _load_label_encoder():
    candidates = [CACHE_DIR / "pokemon_label_encoder.pkl", MODELE_DIR / "pokemon_label_encoder.pkl"]
    for p in candidates:
        if p.exists():
            try:
                return joblib.load(p)
            except Exception:
                continue
    return None


def main():
    st.set_page_config(page_title="Pokemon", layout="wide")
    ui.inject_global_styles()
    right = ui.icon_html("pokemon", "Pokemon", size=18)
    ui.render_header(
        '<i class="fas fa-bolt"></i> Pokemon — Prédiction supervisée',
        "Prédisez les types à partir des statistiques — upload CSV ou prédiction manuelle.",
        right_html=right,
        show_logo=True,
    )

    ui.page_card_start()

    with st.spinner("Chargement du modèle Pokémon..."):
        pipe, path = _load_pipeline()
    status_text = "<i class='fas fa-check-circle'></i> Modèle chargé" if pipe is not None else "<i class='fas fa-circle-exclamation'></i> Modèle absent"
    st.markdown(f"<div class='inline-flex rounded-full bg-sky-50 px-3 py-1 text-sm font-medium text-sky-700 ring-1 ring-sky-100'>{status_text}</div>", unsafe_allow_html=True)

    if pipe is None:
        st.warning("Aucun pipeline supervisé trouvé. Exécutez les scripts d'entraînement.")

    feature_names = _load_feature_names()
    le = _load_label_encoder()

    # Confusion matrix section
    cm_candidates = [CACHE_DIR / "pokemon_confusion_matrix.png", MODELE_DIR / "pokemon_confusion_matrix.png"]
    cm_path = next((path for path in cm_candidates if path.exists()), None)
    if cm_path is not None:
        st.markdown("<div style='margin: 24px 0; border-top: 1px solid #e2e8f0;'></div>", unsafe_allow_html=True)
        with st.expander("<i class='fas fa-table'></i> Visualiser la matrice de confusion", expanded=False):
            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(str(cm_path), use_column_width=True)
            with col2:
                st.markdown(
                    (
                        "<p style='font-size: 14px; color: #6b7280; line-height: 1.6;'>"
                        "<b>Matrice de confusion</b> sur l'ensemble de test — montre les prédictions correctes "
                        "et les confusions par classe.</p>"
                    ),
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='margin: 24px 0;'></div>", unsafe_allow_html=True)

    # Upload CSV section
    st.markdown("<h3 style='font-size: 20px; font-weight: 700; margin: 0 0 12px 0;'><i class='fas fa-file-upload'></i> Upload & Prédiction (Batch)</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 14px; color: #6b7280; margin: 0 0 12px 0;'>Uploadez un CSV avec vos données pour obtenir les prédictions en masse.</p>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Uploader un CSV avec les statistiques", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write(df.head())
        if feature_names:
            missing = [c for c in feature_names if c not in df.columns]
            if missing:
                st.error(f"Colonnes attendues manquantes: {missing}")
            else:
                X = df[feature_names]
                if pipe is not None:
                    preds = _predict_with_model(pipe, X)
                    if le is not None:
                        labels = le.inverse_transform(preds)
                    else:
                        labels = preds
                    df_out = df.copy()
                    df_out["predicted_label"] = labels
                    st.dataframe(df_out)
        else:
            X = df.select_dtypes(include=[np.number])
            if X.shape[1] == 0:
                st.error("Aucune colonne numérique détectée dans le CSV.")
            elif pipe is not None:
                preds = _predict_with_model(pipe, X)
                labels = le.inverse_transform(preds) if le is not None else preds
                df_out = df.copy()
                df_out["predicted_label"] = labels
                st.dataframe(df_out)

    st.markdown("<div style='margin: 24px 0;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='font-size: 20px; font-weight: 700; margin: 0 0 12px 0;'><i class='fas fa-pen-to-square'></i> Prédiction manuelle</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 14px; color: #6b7280; margin: 0 0 12px 0;'>Entrez les statistiques d'un Pokemon pour obtenir sa prédiction instantanée.</p>", unsafe_allow_html=True)
    if feature_names is not None:
        # try sample medians for defaults
        sample = ROOT / "data" / "Pokedex" / "pokedex.csv"
        med = {}
        if sample.exists():
            try:
                sdf = pd.read_csv(sample)
                for c in feature_names:
                    if c in sdf.columns and pd.api.types.is_numeric_dtype(sdf[c].dtype):
                        med[c] = float(sdf[c].median())
            except Exception:
                med = {}

        cols = st.columns(3)
        values = {}
        for i, c in enumerate(feature_names):
            if c.lower() in ("numero", "id", "index"):
                continue
            col = cols[i % 3]
            values[c] = col.number_input(c, value=float(med.get(c, 0.0)))

        if st.button("Prédire le label"):
            row = pd.DataFrame([values])
            Xrow = row.reindex(columns=feature_names, fill_value=0)
            if pipe is not None:
                pred = _predict_with_model(pipe, Xrow)
                label = le.inverse_transform(pred)[0] if le is not None else pred[0]
                st.success(f"Label prédit: {label}")
                probs_arr = _predict_proba_with_model(pipe, Xrow)
                if probs_arr is not None:
                    probs = probs_arr[0]
                    top_idx = np.argsort(probs)[::-1][:5]
                    try:
                        top = {le.inverse_transform([i])[0]: float(probs[i]) for i in top_idx}
                    except Exception:
                        top = {str(i): float(probs[i]) for i in top_idx}
                    st.write(top)
            else:
                st.info("Aucun pipeline disponible — exécutez les scripts d'entraînement pour obtenir des prédictions réelles.")

    else:
        st.info("Feature names introuvables — exécutez le script d'entraînement pour générer `pokemon_feature_names.json`.")

    ui.page_card_end()


if __name__ == "__main__":
    main()
