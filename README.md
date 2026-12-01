# Pipeline MLOps de bout en bout - Classification Breast Cancer

**Auteur :** Aimé GOETSCHEL  
**Dépôt :** https://github.com/Aimegoe/projetFinalMLOPS

---

## 1. Présentation du projet

Ce projet implémente une chaîne **MLOps** complète et reproductible appliquée au jeu de données *Breast Cancer Wisconsin* (569 échantillons, 30 caractéristiques cliniques) :

- **Versioning de code et de données :** Git (`dev` / `main`) et **DVC** (`data/raw/breast_cancer.csv.dvc`).
- **Suivi d'expériences :** **MLflow** pour la journalisation des paramètres, métriques (`f1_score`, `accuracy`) et artefacts modèles.
- **Optimisation d'hyperparamètres :** **Optuna** (8 trials avec validation croisée stratifiée 5 folds, meilleur score **CV F1 = 0.9684**).
- **Orchestration de pipeline :** **ZenML** (`load_data` -> `train_model` -> `evaluate_model` -> `export_model`) avec mise en cache des étapes.
- **Déploiement & Rollback :** API REST **FastAPI** (`/health`, `/predict`) conteneurisée via **Docker Compose** avec bascule `v1` -> `v2` -> `rollback` sans reconstruction d'image.

---

## 2. Structure du dépôt

```text
projetFinalMLOPS/
├── app/
│   └── main.py                   # API FastAPI (/health et /predict)
├── data/
│   ├── raw/
│   │   └── breast_cancer.csv.dvc # Suivi DVC des données brutes
│   └── processed/                # Jeux train.csv et test.csv
├── models/
│   ├── current/                  # Modèle actif monté en volume Docker
│   ├── v1/model.joblib           # Artefact baseline (v1)
│   └── v2/model.joblib           # Artefact optimisé Optuna (v2)
├── pipelines/
│   └── zenml_pipeline.py         # Pipeline orchestré ZenML
├── src/
│   ├── train.py                  # Entraînement baseline & Random Forest + MLflow
│   └── optimize.py               # Étude Optuna (8 trials) + MLflow nested runs
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── README.md
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install scikit-learn pandas numpy joblib mlflow optuna zenml fastapi uvicorn
python src/train.py
mlflow ui --port 5000
python src/optimize.py
zenml init
python pipelines/zenml_pipeline.py
zenml pipeline runs list
Copy-Item "models\v1\model.joblib" "models\current\model.joblib" -Force
$env:MODEL_VERSION = "v1"
docker compose up -d --build
Copy-Item "models\v2\model.joblib" "models\current\model.joblib" -Force
$env:MODEL_VERSION = "v2"
docker compose up -d --force-recreate
Copy-Item "models\v1\model.joblib" "models\current\model.joblib" -Force
$env:MODEL_VERSION = "v1 (rollback)"
docker compose up -d --force-recreate
