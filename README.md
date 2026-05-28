---
title: ML-M2 Platform
emoji: 📊
colorFrom: purple
colorTo: blue
sdk: streamlit
sdk_version: "1.41.0"
app_file: app.py
pinned: false
python_version: "3.12"
---

# ML-M2 - Machine Learning Platform

Production-grade ML platform with professional dashboard interface, clean layered architecture, and complete MLOps workflow.

## Fiche Descriptive

| Champ | Description |
|------|-------------|
| Nom du projet | ML-M2 |
| Type | Plateforme Machine Learning avec interface Streamlit |
| Objectif | Fournir trois cas d'usage ML en production: prediction Pokemon, classification Sonar et clustering Fruits |
| Langage principal | Python |
| Interface | Streamlit |
| Architecture | Clean architecture avec couches domain, application, infrastructure et presentation |
| Stockage des artefacts | Dossier local `artifacts/` |
| Deploiement | Hugging Face Space + model repos |

### Fiche du pipeline

| Etape | Description |
|------|-------------|
| 1. Preparation des donnees | Chargement des datasets Pokemon et Sonar depuis `data/` |
| 2. Entrainement | Lancement des scripts `train_pokemon_supervised.py`, `train_sonar_supervised.py` et `train_fruits_unsupervised.py` |
| 3. Evaluation | Calcul des metriques principales: R^2 pour Pokemon, accuracy/F1 pour Sonar, silhouette pour Fruits |
| 4. Sauvegarde | Export des modeles et metriques dans `artifacts/` |
| 5. Smoke test | Verification rapide via `scripts/smoke_test_artifacts.py` |
| 6. Publication | Upload des artefacts vers Hugging Face puis deploiement du Space Streamlit |

**Features:**
- **Pokémon Win Rate Prediction** : Supervised regression (Gradient Boosting, R² = 0.9499)
- **Sonar Signal Classification** : Supervised learning (accuracy/F1)
- **Fruits Clustering** : Unsupervised learning (KMeans + silhouette) with local XAI using SHAP
- **Professional Web Dashboard** : Streamlit interface with modern, clean design
- **CI/CD Pipeline** : GitHub Actions → Hugging Face (Preview/Production)

## Repository Structure

```text
ML-M2/
├─ .github/
│  ├─ workflows/
│  │  ├─ ci.yml                     # Train & smoke test
│  │  ├─ deploy-preview.yml         # Preview deployment
│  │  └─ promote-to-prod.yml        # Production promotion
│  ├─ ISSUE_TEMPLATE/
│  │  ├─ bug_report.yml
│  │  └─ feature_request.yml
│  ├─ CODEOWNERS
│  └─ pull_request_template.md
├─ src/ml_m2/                       # Package source
│  ├─ domain/                       # Domain entities
│  ├─ application/                  # Use cases and orchestration
│  ├─ infrastructure/               # Artifact access and external services
│  ├─ presentation/streamlit/       # Streamlit UI, styles, and pages
│  ├─ paths.py                      # Path configuration
│  ├─ pokemon.py                    # Pokemon pipeline (7 features → win rate)
│  ├─ sonar.py                      # Sonar pipeline (60 features → class R/M)
│  ├─ fruits.py                     # Fruits pipeline (2 features → cluster)
│  └─ smoke.py                      # Validation tests
├─ scripts/
│  ├─ _bootstrap.py                 # Import path setup
│  ├─ train_pokemon_supervised.py   # Pokemon model training
│  ├─ train_sonar_supervised.py     # Sonar model training
│  ├─ train_fruits_unsupervised.py  # Fruits model training
│  └─ smoke_test_artifacts.py       # Smoke tests
├─ data/
│  ├─ Index.txt
│  ├─ sonar.all-data.csv            # 208 rows, 60 features
│  ├─ sonar.names.txt
│  ├─ sonar.rocks.txt
│  └─ Pokedex/
│     ├─ pokedex.csv                # Pokemon stats
│     ├─ combats.csv                # Battle data
│     ├─ dataset.csv
│     ├─ poke_type_chart.csv
│     └─ tests.csv
├─ artifacts/                       # Generated (gitignored)
│  ├─ pokemon_supervised.joblib
│  ├─ sonar_supervised_classifier.joblib
│  └─ fruits_unsupervised_pipeline.joblib
├─ app.py                           # Streamlit web interface
├─ pyproject.toml                   # Package config
├─ requirements.txt                 # Dependencies
└─ README.md                         # This file
```

## Quick Start

### 1. Setup Environment

```bash
pip install -r requirements.txt
```

### 2. Train Models

From the repository root:

```bash
python scripts/train_pokemon_supervised.py
python scripts/train_sonar_supervised.py
python scripts/train_fruits_unsupervised.py
```

**Output**: Models saved to `artifacts/`
- `pokemon_supervised.joblib` (Gradient Boosting regressor)
- `sonar_supervised_classifier.joblib` (best classifier on Sonar)
- `fruits_unsupervised_pipeline.joblib` (KMeans clustering pipeline)

### 3. Validate Installation

```bash
python scripts/smoke_test_artifacts.py
```

Expected output:
```
Pokemon prediction: 0.2227 (22.27% win rate)
Sonar class: M
Fruits cluster: 2
Smoke tests passed
```

### 4. Launch Web Dashboard

```bash
streamlit run app.py
```

**Dashboard Features:**
- **Home** : Platform overview with feature highlights and model status
- **Pokémon** : Input 7 Pokémon stats to predict win rate (0-100%)
  - Color-coded recommendations: Green (>75%), Yellow (50-75%), Red (<50%)
- **Sonar** : Upload CSV (60 features) or use embedded sample for class prediction (R/M)
- **Fruits** : Cluster prediction from two numeric variables with local XAI and a SHAP waterfall chart
- **Documentation** : Technical details and usage instructions

**Design:**
- Professional navy accent theme based on `#051937`
- No emojis, professional typography
- Reusable dashboard components and layered Streamlit pages
- Responsive layout

## Clean Architecture

The project is organized to keep the business logic independent from the UI:

- `src/ml_m2/domain/` contains shared entities such as artifact summaries.
- `src/ml_m2/application/` exposes prediction and dashboard use cases.
- `src/ml_m2/infrastructure/` handles artifact loading and Hugging Face downloads.
- `src/ml_m2/presentation/streamlit/` contains the Streamlit pages, components, styles, and app entrypoint.
- `app.py` stays as the thin startup script.

## Machine Learning Models

### Pokémon Model

**Objective**: Predict win rate (0-100%) from base stats

**Input Features** (7 numeric values):
1. POINTS_DE_VIE (HP)
2. NIVEAU_ATTAQUE (Attack)
3. NIVEAU_DEFENSE (Defense)
4. NIVEAU_ATTAQUE_SPECIALE (Sp. Attack)
5. NIVEAU_DEFENSE_SPECIALE (Sp. Defense)
6. VITESSE (Speed)
7. GENERATION (Generation)

**Model**: Gradient Boosting (100 estimators)
- Training R²: 0.9499
- Validation R²: 0.9499
- Test set: 25% of combats data

### Sonar Model

**Objective**: Classify sonar signals into `R` (Rock) or `M` (Mine)

**Input Features**: 60 numeric values (frequency magnitudes)

**Pipeline**:
1. Train/validation split (stratified)
2. Model comparison (Logistic Regression, SVC, Random Forest, KNN)
3. Select best model by accuracy then F1

**Performance**:
- Validation Accuracy and F1 reported in `sonar_metrics.json`
- Training set: 208 observations

### Fruits Model

**Objective**: Cluster fruit samples from two numeric dimensions

**Input Features**: 2 numeric values from `data/fruits - fruits.csv`

**Pipeline**:
1. StandardScaler (normalize features)
2. KMeans search on k=2..5
3. Select best k by silhouette score

**XAI**: local explanations are provided with SHAP on the cluster assignment to show which variables push a sample toward the predicted cluster.

**Visualization**: the Fruits tab now shows a waterfall chart for the SHAP contributions, plus the top contributing variables and a ranked table.

## GitHub Configuration

For CI/CD pipeline, configure these in **repository settings**:

### Secrets
- `HF_TOKEN`: Hugging Face API token (from https://huggingface.co/settings/tokens)

### Variables
- `HF_MODEL_REPO_PREVIEW`: Preview **model** repo (e.g. `Manitriniaina2002/ML-M2-preview`)
- `HF_MODEL_REPO_PROD`: Production **model** repo (e.g. `Manitriniaina2002/ML-M2`)
- `HF_SPACE_REPO`: Streamlit **Space** (e.g. `Manitriniaina2002/ML-M2`)

## Hugging Face Space (Streamlit dashboard)

The Streamlit app runs on a [Hugging Face Space](https://huggingface.co/docs/hub/spaces) and loads **preview** models at startup.

| Role | Example repo | HF type |
|------|----------------|---------|
| Streamlit app | `Manitriniaina2002/ML-M2` | Space |
| Preview models | `Manitriniaina2002/ML-M2-preview` | Model |
| Production models | `Manitriniaina2002/ML-M2` | Model |

1. Set GitHub variables `HF_SPACE_REPO` and `HF_MODEL_REPO_PREVIEW` (see table above).
2. Run **deploy-preview-models** on `develop`/`staging`, then **deploy-streamlit-space** runs automatically.
3. Space secrets (optional): `HF_TOKEN` if preview models are private.

Space URL: `https://huggingface.co/spaces/Manitriniaina2002/ML-M2`

**Important:** `ML-M2-preview` is a **Model** repository (weights), not a Space. Do not open it under the Spaces tab.

| What | URL |
|------|-----|
| Streamlit app (Space) | https://huggingface.co/spaces/Manitriniaina2002/ML-M2 |
| Preview models (Model) | https://huggingface.co/Manitriniaina2002/ML-M2-preview |
| Production models (Model) | https://huggingface.co/Manitriniaina2002/ML-M2 |

If you see an empty Space named `ML-M2-preview`, delete it under **Settings → Delete this Space** (it was created by mistake and is not used by CI).

## CI/CD Workflows

### `ci.yml` (On every push)
- Train both Pokémon and Sonar models
- Run smoke tests
- Requires: passing tests

### `deploy-preview.yml` (On main branch)
- Train models
- Upload artifacts to preview Hugging Face repo
- Creates model cards with metrics

### `promote-to-prod.yml` (Manual trigger)
- Requires approval
- Copies artifacts from preview to production repo
- Final deployment stage
