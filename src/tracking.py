import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from .config import FEATURES, MLFLOW_URI, EXPERIMENT, SEED
from .data import load_data
from .train import train


def tracked_run(model_name, seed=SEED, run_name=None, **params):
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name or model_name) as run:
        model, info = train(model_name, seed, save=False, **params)
        # TODO (Exercice 6) : enregistrer dans MLflow
        #   1. les paramètres : model, seed et les hyperparamètres (mlflow.log_params)
        mlflow.log_params({"model": model_name, "seed": seed, **params})
        #   2. l'empreinte des données (16 premiers caractères) : mlflow.log_param("data_sha256", ...)
        mlflow.log_param("data_sha256", info["data_sha256"][:16])
        #   3. les métriques de test (info["metrics"]) et de validation croisée (info["cv"]) : mlflow.log_metrics
        mlflow.log_metrics({ **info["metrics"], **info["cv"] })
        #   4. le modèle, avec sa signature (infer_signature) et un exemple d'entrée :
        #        mlflow.sklearn.log_model(model, name="model", signature=..., input_example=...,
        #                                 serialization_format="cloudpickle")   # requis pour les modèles à base d'arbres (MLflow 3)
        input_example = load_data()[FEATURES].head(5)
        signature = infer_signature(input_example, model.predict(input_example))
        mlflow.sklearn.log_model( model, name="model", signature=signature, input_example=input_example, serialization_format="cloudpickle")
        return run.info.run_id, info
