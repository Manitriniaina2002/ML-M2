# Repository Settings Checklist (ML-M2)

This checklist matches the branch model now in this repo:
- `main` (production)
- `staging` (pre-production validation)
- `develop` (integration)

## 1) Branch Protection Rules

Open: **GitHub -> Repository -> Settings -> Branches -> Add rule**

### Rule A: `main`
- Branch name pattern: `main`
- Enable **Require a pull request before merging**
  - Required approvals: **1** (or 2 if you want stricter review)
  - Enable **Dismiss stale pull request approvals when new commits are pushed**
  - Enable **Require review from Code Owners**
- Enable **Require status checks to pass before merging**
  - Required checks:
    - `train-and-smoke-test`
- Enable **Require conversation resolution before merging**
- Enable **Require linear history**
- Enable **Do not allow bypassing the above settings** (recommended)
- Enable **Restrict who can push to matching branches** (optional; keep maintainers only)
- Disable force push and branch deletion for `main`

### Rule B: `staging`
- Branch name pattern: `staging`
- Enable **Require a pull request before merging**
  - Required approvals: **1**
- Enable **Require status checks to pass before merging**
  - Required checks:
    - `train-and-smoke-test`
- Enable **Require conversation resolution before merging**
- Keep force push disabled (recommended)

### Rule C: `develop`
- Branch name pattern: `develop`
- Enable **Require status checks to pass before merging**
  - Required checks:
    - `train-and-smoke-test`
- PR requirement optional (recommended ON for teams)

## 2) Default Branch

Open: **Settings -> Branches -> Default branch**
- Keep default branch as: `main`

## 3) GitHub Secrets and Variables (Required for HF MLOps)

Open: **Settings -> Secrets and variables -> Actions**

### Secrets
- Name: `HF_TOKEN`
- Value: your Hugging Face write token (scope must allow writing to model repos)

### Variables
- Name: `HF_MODEL_REPO_PREVIEW`
- Value format: `username/repo`
- Example: `Manitriniaina2002/ml-m2-preview`

- Name: `HF_MODEL_REPO_PROD`
- Value format: `username/repo` (Hugging Face **model** repo)
- Example: `Manitriniaina2002/ML-M2`

- Name: `HF_SPACE_REPO`
- Value format: `username/space-name` (Hugging Face **Space** for Streamlit)
- Example: `Manitriniaina2002/ML-M2`
- May share the same `username/repo` id as the prod **model** repo; HF treats `spaces/...` and model repos separately.
- Do **not** create a Space named `ML-M2-preview`; preview artifacts belong in the **model** repo `Manitriniaina2002/ML-M2-preview`.
- Remove unused GitHub variable `HF_SPACE_REPO_PREVIEW` if present (not used by workflows).

## 4) Actions Permissions

Open: **Settings -> Actions -> General**
- Allow: **Allow all actions and reusable workflows** (or selected trusted actions)
- Workflow permissions: **Read repository contents and packages**
- Enable: **Allow GitHub Actions to create and approve pull requests** (optional)

## 5) Environments (Optional but Recommended)

Open: **Settings -> Environments**

Create environment: `preview`
- Optional protection: required reviewers = 0 or 1

Create environment: `production`
- Protection: required reviewers = 1+
- Optional wait timer: 5-15 minutes

Then wire environment names in deployment workflows if needed.

## 6) Pull Request Hygiene

Open: **Settings -> General**
- Enable auto-delete head branches after merge
- Keep squash merge enabled (recommended)
- Optionally disable merge commits for cleaner history

## 7) Branch Usage Policy

- Feature work: `feature/<topic>` from `develop`
- Promotion to pre-prod: PR `develop` -> `staging`
- Promotion to prod: PR `staging` -> `main`
- Manual promotion workflow: run `promote-preview-to-prod` only after `staging` validation
