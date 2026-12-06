import numpy as np
from src.data import make_raw_dataset, validate_data, fingerprint
from src.config import FEATURES, TARGET


def test_dataset_is_valid():
    df = make_raw_dataset()
    assert validate_data(df) == []
    assert len(df) == 569


def test_validate_detects_missing_values():
    df = make_raw_dataset()
    df.loc[0, FEATURES[0]] = np.nan
    assert validate_data(df) != []


def test_validate_detects_missing_column():
    df = make_raw_dataset().drop(columns=[TARGET])
    assert validate_data(df) != []


def test_fingerprint_is_stable():
    make_raw_dataset()
    assert fingerprint() == fingerprint()
