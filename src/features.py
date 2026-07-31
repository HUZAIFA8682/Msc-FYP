"""
Feature encoding for the TON_IoT Train_Test_Network dataset (Bro/Zeek
connection-log style flow records).

We use a compact, standard set of flow-level features rather than all 44
raw columns, since most of the DNS/SSL/HTTP-specific fields are '-' for
the majority of flows (they only apply to that protocol). This mirrors
common practice in the TON_IoT / NetFlow-based IDS literature reviewed
in Chapter 2.

Numeric features:  duration, src_bytes, dst_bytes, missed_bytes,
                    src_pkts, src_ip_bytes, dst_pkts, dst_ip_bytes
Categorical (label-encoded): proto, service, conn_state
"""
import numpy as np
import pandas as pd

NUMERIC_COLS = [
    "duration", "src_bytes", "dst_bytes", "missed_bytes",
    "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes",
]
CATEGORICAL_COLS = ["proto", "service", "conn_state"]


class FeatureEncoder:  # Converts raw network-flow rows into pure numbers the ML model can use.
    def __init__(self):
        self.categories_: dict[str, list[str]] = {}
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "FeatureEncoder":
        for col in CATEGORICAL_COLS:
            self.categories_[col] = sorted(df[col].astype(str).unique().tolist())
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:   #Turns a batch of rows into a NumPy array of numbers.
        assert self.fitted, "call fit() before transform()"
        parts = [df[NUMERIC_COLS].to_numpy(dtype=float)]
        for col in CATEGORICAL_COLS:
            cats = self.categories_[col]
            idx_map = {c: i for i, c in enumerate(cats)}
            codes = df[col].astype(str).map(lambda v: idx_map.get(v, -1)).to_numpy(dtype=float)
            parts.append(codes.reshape(-1, 1))
        return np.hstack(parts)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    @property
    def feature_names(self) -> list[str]:
        return NUMERIC_COLS + CATEGORICAL_COLS
