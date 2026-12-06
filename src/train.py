import argparse
import json
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from .config import FEATURES, TARGET, SEED, RAW_PATH, REF_PATH, MODEL_PATH, METRICS_PATH
from .data import load_data, validate_data, fingerprint


def build_model(name, seed=SEED, **params):
    if name == "logreg":
        est = LogisticRegression(C=params.get("C", 1.0), max_iter=2000, random_state=seed)
    elif name == "rf":
        est = RandomForestClassifier(n_estimators=params.get("n_estimators", 100),
                                     max_depth=params.get("max_depth"), random_state=seed)
    elif name == "gb":
        est = GradientBoostingClassifier(n_estimators=params.get("n_estimators", 100),
                                         learning_rate=params.get("learning_rate", 0.1), random_state=seed)
    else:
        raise ValueError(f"modèle inconnu : {name}")
    return Pipeline([("scaler", StandardScaler()), ("clf", est)])


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
    }


def split(df, seed=SEED):
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=seed)


def train(model_name="rf", seed=SEED, data_path=RAW_PATH, save=True, **params):
    df = load_data(data_path)
    errors = validate_data(df)
    if errors:
        raise ValueError(f"Données invalides : {errors}")
    X_tr, X_te, y_tr, y_te = split(df, seed)
    model = build_model(model_name, seed, **params)
    # sélection SANS toucher au jeu de test : validation croisée sur l'entraînement uniquement
    cv = cross_validate(model, X_tr, y_tr, cv=5, scoring=["recall", "f1"])
    model.fit(X_tr, y_tr)
    info = {
        "model": model_name, "params": params, "seed": seed,
        "data_sha256": fingerprint(data_path),
        "metrics": evaluate(model, X_te, y_te),
        "cv": {"cv_recall": float(np.mean(cv["test_recall"])), "cv_f1": float(np.mean(cv["test_f1"]))},
    }
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(info, indent=2))
        ref = X_tr.copy()
        ref[TARGET] = y_tr.values
        ref.to_csv(REF_PATH, index=False)           # jeu de référence pour la supervision
    return model, info


def main():
    p = argparse.ArgumentParser(description="Entraînement du classifieur")
    p.add_argument("--model", default="rf", choices=["logreg", "rf", "gb"])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n-estimators", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--C", type=float, default=1.0)
    a = p.parse_args()
    params = {}
    if a.model == "logreg":
        params = {"C": a.C}
    elif a.model == "rf":
        params = {"n_estimators": a.n_estimators, "max_depth": a.max_depth}
    elif a.model == "gb":
        params = {"n_estimators": a.n_estimators}
    _, info = train(a.model, a.seed, **params)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
