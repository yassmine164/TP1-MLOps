import json
import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from .config import MLFLOW_URI, MODEL_NAME, MODEL_PATH, META_PATH


def register_champion(run_id):
    mlflow.set_tracking_uri(MLFLOW_URI)
    #   1. enregistrer le modèle du run dans le registre : mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    #   2. poser l'alias "champion" sur la version créée : MlflowClient().set_registered_model_alias(...)
    client = MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    #   3. retourner le numéro de version
    return int(mv.version)


def export_champion():
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    run = client.get_run(mv.run_id)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    meta = {
        "registry_name": MODEL_NAME, "registry_version": int(mv.version), "run_id": mv.run_id,
        "model": run.data.params.get("model"),
        "params": {k: v for k, v in run.data.params.items() if k not in ("model", "seed", "data_sha256")},
        "metrics": {k: v for k, v in run.data.metrics.items()},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    return meta
