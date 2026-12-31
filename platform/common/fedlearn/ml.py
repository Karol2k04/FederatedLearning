"""Helpers of the platform: reading an uploaded CSV file with patients.

There is no training here. All calculations come from the same files that are used
in the experiments: federated.py, fl_hospital.py, fl_server.py and prepare_data.py.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from prepare_data import FEATURES as FEATURE_POSITIONS

FEATURES = list(FEATURE_POSITIONS)  # names of the 13 features
LABEL = "num"                       # 0 = healthy, 1-4 = sick
REQUIRED_COLUMNS = FEATURES + [LABEL]
MODEL_TYPES = {"rf": "Random forest", "logreg": "Logistic regression", "mlp": "MLP"}


def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Read an uploaded CSV file and check its columns."""
    text = raw.decode("utf-8-sig", errors="replace")
    sep = ";" if text.count(";") > text.count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep, na_values=["?", "", "NA", "NaN", "nan"])
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    df = df[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    rows = len(df)
    df = df[df[LABEL].notna()].reset_index(drop=True)
    df.attrs["rejected_rows"] = rows - len(df)  # patients without a diagnosis, shown in the panel
    sick = int((df[LABEL] > 0).sum())
    if min(sick, len(df) - sick) < 4:
        raise ValueError("The file needs at least 4 healthy and 4 sick patients")
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return X and y in the same form as read_data() in prepare_data.py."""
    X = df[FEATURES].astype(float).replace(-9, np.nan)
    X["chol"] = X["chol"].replace(0, np.nan)
    y = (df[LABEL] > 0).astype(int)
    return X, y


def missing_summary(df: pd.DataFrame) -> dict[str, int]:
    """Number of missing values in every feature that has any."""
    X, _ = clean(df)
    return {c: int(n) for c, n in X.isna().sum().items() if n > 0}
