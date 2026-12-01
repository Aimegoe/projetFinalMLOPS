import os
import json
from pathlib import Path
from typing import List
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/models/current/model.joblib"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")

app = FastAPI(title="Breast Cancer MLOps API", version=MODEL_VERSION)

model_bundle = None
model_meta = {}

def load_artifact():
    global model_bundle, model_meta
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")
    model_bundle = joblib.load(MODEL_PATH)
    meta_path = MODEL_PATH.with_name("metadata.json")
    if meta_path.exists():
        model_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        model_meta = {"version": MODEL_VERSION}

@app.on_event("startup")
def startup_event():
    load_artifact()

class PredictRequest(BaseModel):
    features: List[float]

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": os.getenv("MODEL_VERSION", MODEL_VERSION),
        "model_path": str(MODEL_PATH),
        "metadata": model_meta,
    }

@app.post("/predict")
def predict(req: PredictRequest):
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    if len(req.features) != 30:
        raise HTTPException(status_code=400, detail=f"30 features attendues, {len(req.features)} reçues")
    X = np.array(req.features, dtype=float).reshape(1, -1)
    estimator = model_bundle["model"] if isinstance(model_bundle, dict) and "model" in model_bundle else model_bundle
    pred = int(estimator.predict(X)[0])
    proba = float(estimator.predict_proba(X)[0][pred]) if hasattr(estimator, "predict_proba") else None
    return {
        "prediction": pred,
        "label": "benign" if pred == 1 else "malignant",
        "probability": round(proba, 4) if proba is not None else None,
        "model_version": os.getenv("MODEL_VERSION", MODEL_VERSION),
    }
