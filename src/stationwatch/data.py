import hashlib
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours


@dataclass(frozen=True)
class Split:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_data() -> pd.DataFrame:
    return make_station_hours()


def split_data(df: pd.DataFrame, seed: int) -> Split:
    # 60/20/20 stratified
    X, y = df[FEATURES], df[TARGET]
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed
    )
    return Split(X_train, X_val, X_test, y_train, y_val, y_test)


def fingerprint(X: pd.DataFrame, y: pd.Series) -> str:
    rows = X.assign(**{TARGET: y})
    hashed = pd.util.hash_pandas_object(rows, index=True).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()
