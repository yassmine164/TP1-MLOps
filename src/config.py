from pathlib import Path

SEED = 42
FEATURES = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry",
    "mean fractal dimension",
]
TARGET = "malignant"          # 1 = tumeur maligne, 0 = bénigne

RAW_PATH = Path("data/raw.csv")
REF_PATH = Path("data/reference.csv")       # données d'entraînement = référence pour la dérive
MODEL_PATH = Path("models/model.joblib")
METRICS_PATH = Path("models/metrics.json")
META_PATH = Path("models/metadata.json")
PRED_LOG = Path("logs/predictions.jsonl")

MLFLOW_URI = "sqlite:///mlflow.db"
EXPERIMENT = "breast-cancer-mlops"
MODEL_NAME = "breast-cancer-classifier"
