---
title: Pokemon Battle Predictor
emoji: "⚔️"
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.35.0
app_file: app.py
pinned: false
---

# Pokemon Battle Predictor

Application Streamlit de prediction du taux de victoire Pokemon.

Preview deployment marker: branch preview/hf-space-test.

## Features

- Saisie des statistiques principales
- Prediction d'un taux de victoire
- Recommandation rapide (Tres fort, Fort, Moyen, Faible)

## Notes

- Si le fichier modele n'est pas present, l'application utilise un score de secours.
- Pour de meilleures predictions, ajouter `modele/modele_pokemon.mod` au Space.

## Régénérer le modèle (local)

Pour recréer le modèle `modele/modele_pokemon.mod` localement depuis les données et l'inclure dans le Space :

```bash
# activer le virtualenv
source .venv/bin/activate   # (Windows PowerShell: .\.venv\Scripts\Activate.ps1)
pip install -r requirements.txt

# Entraîner le régressseur et sauvegarder dans `modele/`
python scripts/train_pokemon_regressor.py --data-dir data/Pokedex --output-dir modele --random-state 42

# Convertir l'artefact en pipeline chargeable par l'API
python scripts/make_pipeline.py

# Copier le modèle généré dans le répertoire du Space (optionnel pour déploiement)
cp modele/modele_pokemon.mod hf_space/modele_pokemon.mod
```

## Commandes de démarrage (local)

- Démarrer l'API FastAPI (port 8000) :

```bash
uvicorn main:app --reload
```

- Démarrer l'interface Streamlit (port 8501) :

```bash
streamlit run hf_space/app.py
```

## Déploiement sur Hugging Face Spaces

Le dépôt contient un workflow GitHub Actions `.github/workflows/deploy-hf-space.yml` qui synchronise `hf_space/` vers le Space principal. Avant de lancer le workflow, configurez :

- un secret repository `HF_TOKEN` (token Hugging Face avec droits `write` sur le Space)
- une variable de repo `HF_SPACE_REPO` contenant `username/space-name`

Le workflow se déclenche sur `push` vers `main` ou manuellement (`workflow_dispatch`). Il copie `hf_space/`, `app.py`, `requirements.txt` et `modele/` (sauf les CSV/PICKLE/PNG exclus) vers le Space.

