import hashlib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from .config import FEATURES, TARGET, RAW_PATH


def make_raw_dataset(path=RAW_PATH):
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame[FEATURES].copy()
    df[TARGET] = (1 - bunch.target).astype(int)      # sklearn : 0 = malin ; on inverse
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_data(path=RAW_PATH):
    return pd.read_csv(path)


def validate_data(df):
    errors = []
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return [f"colonnes manquantes : {missing}"]
    if df[required].isna().any().any():
        errors.append("valeurs manquantes détectées")
    # a) Aucune valeur négative dans les caractéristiques
    if (df[FEATURES] < 0).any().any():
        errors.append("valeurs négatives détectées dans les caractéristiques")
    # b) La cible doit être binaire
    if not df[TARGET].isin([0, 1]).all():
        errors.append("la cible doit être binaire (0 ou 1)")
    # c) La part de malins doit être comprise entre 20 % et 80 %
    proportion = df[TARGET].mean()
    if not 0.20 <= proportion <= 0.80:
        errors.append("la part de malins doit être comprise entre 20 % et 80 %")
    return errors


def fingerprint(path=RAW_PATH):
    # Calcul de l'empreinte SHA-256 par blocs de 8192 octets.
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()
    raise NotImplementedError("À compléter")
