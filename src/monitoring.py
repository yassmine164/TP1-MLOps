import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def psi(ref, cur, bins=5, eps=1e-4):
    # Calculer les bornes à partir des quantiles de la référence
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf

    # Calculer les proportions dans chaque intervalle
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    p_ref = ref_counts / len(ref)
    p_cur = cur_counts / len(cur)

    # Éviter les proportions nulles
    p_ref = np.clip(p_ref, eps, None)
    p_cur = np.clip(p_cur, eps, None)

    # Calculer le PSI
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))

def drift_report(ref_df, cur_df, features, psi_threshold=0.2, alpha=0.01):
    rows = []
    for f in features:
        ks = stats.ks_2samp(ref_df[f], cur_df[f])
        p = psi(ref_df[f], cur_df[f])
        rows.append({"feature": f, "psi": p, "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                     "drift": bool(p > psi_threshold or ks.pvalue < alpha)})
    return pd.DataFrame(rows)


def read_prediction_log(path):
    with open(path, encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(line) for line in fh if line.strip()])


def performance(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0)}
