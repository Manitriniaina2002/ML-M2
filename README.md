# ML-M2

Repository configured for a clean **GitHub + MLOps** workflow:
- Pokemon: supervised classification (`TYPE_1`)
- Sonar: unsupervised clustering (PCA + KMeans)
- Deployment flow: **CI -> Preview (HF) -> Prod (HF)**

## Repository Structure

```text
ML-M2/
├─ .github/
│  ├─ workflows/
│  │  ├─ ci.yml
│  │  ├─ deploy-preview.yml
│  │  └─ promote-to-prod.yml
│  ├─ ISSUE_TEMPLATE/
│  │  ├─ bug_report.yml
│  │  └─ feature_request.yml
│  ├─ CODEOWNERS
│  └─ pull_request_template.md
├─ data/
│  ├─ sonar.all-data.csv
│  └─ Pokedex/
│     └─ dataset.csv (+ related files)
├─ scripts/
│  ├─ train_pokemon_supervised.py
│  ├─ train_sonar_unsupervised.py
│  ├─ smoke_test_artifacts.py
│  ├─ upload_models_to_hf.py
│  └─ promote_hf_models.py
├─ artifacts/                  # generated locally (ignored)
├─ requirements.txt
└─ README.md
```

## Local Run

```powershell
& 'C:\Python314\python.exe' -m pip install -r requirements.txt
& 'C:\Python314\python.exe' scripts/train_pokemon_supervised.py
& 'C:\Python314\python.exe' scripts/train_sonar_unsupervised.py
& 'C:\Python314\python.exe' scripts/smoke_test_artifacts.py
```

## Required GitHub Settings

Set these in **GitHub repository settings**:
- Secret: `HF_TOKEN`
- Variable: `HF_MODEL_REPO_PREVIEW` (format: `username/repo`)
- Variable: `HF_MODEL_REPO_PROD` (format: `username/repo`)

## Workflows

- `ci.yml`: train both models and run smoke tests.
- `deploy-preview.yml`: train + upload artifacts to preview Hugging Face model repo.
- `promote-to-prod.yml`: promote artifacts from preview repo to prod repo (manual approval input).
