import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import Field, create_model

from src.config import FEATURES, MODEL_PATH, META_PATH, PRED_LOG

app = FastAPI(title="API de tri — Breast Cancer (TP MLOps)", version="1.0.0")

# Schéma d'entrée généré à partir de la configuration (noms sans espaces, valeurs >= 0)
Patient = create_model(
    "Patient",
    **{f.replace(" ", "_"): (float, Field(..., ge=0, description=f)) for f in FEATURES},
)

_state = {"model": None, "meta": {}, "n": 0, "n_malignant": 0}


def get_model():
    if _state["model"] is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Modèle indisponible")
        _state["model"] = joblib.load(MODEL_PATH)
        if META_PATH.exists():
            _state["meta"] = json.loads(META_PATH.read_text())
    return _state["model"]


@app.get("/health")
def health():
    get_model()
    return {"status": "ok",
            "model_version": _state["meta"].get("registry_version")}


@app.post("/predict")
def predict(patient: Patient):
    model = get_model()
     # 1. Construire un DataFrame d'une seule ligne
    valeurs = {
        f: getattr(patient, f.replace(" ", "_"))
        for f in FEATURES
    }
    X = pd.DataFrame([valeurs], columns=FEATURES)

    # 2. Calculer la prédiction et la probabilité de malignité
    prediction = int(model.predict(X)[0])

    # Dans le dataset Breast Cancer de scikit-learn :
    # 0 = malignant et 1 = benign
    index_malignant = list(model.classes_).index(0)
    proba_malignant = float(model.predict_proba(X)[0][index_malignant])

    # 3. Mettre à jour les compteurs
    _state["n"] += 1
    if prediction == 0:
        _state["n_malignant"] += 1

    # 4. Journaliser la requête dans un fichier JSONL
    PRED_LOG.parent.mkdir(parents=True, exist_ok=True)

    log_entry = {"timestamp": datetime.now(timezone.utc).isoformat(),
                 **valeurs,
                 "prediction": prediction,
                 "proba_malignant": proba_malignant,
                 }

    with PRED_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

    # 5. Retourner le résultat avec la version du modèle
    return {
        "malignant": bool(prediction == 0),
        "proba_malignant": proba_malignant,
        "model_version": _state["meta"].get("registry_version")
    }



@app.get("/stats")
def stats():
    return {"n_predictions": _state["n"],
            "n_malignant": _state["n_malignant"]}
