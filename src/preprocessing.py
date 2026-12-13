"""Data loading, target construction and cleaning.

Every cleaning rule here is justified in the report.
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/historical_data.csv"
TARGET = "delivery_minutes"


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["created_at", "actual_delivery_time"])


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET] = (df["actual_delivery_time"] - df["created_at"]).dt.total_seconds() / 60
    return df


def drop_bad_rows(df: pd.DataFrame, max_minutes: float = None) -> pd.DataFrame:
    """Remove rows with missing target and extreme targets.

    max_minutes: upper cutoff on the target. The project uses 180 minutes (MAX_MINUTES in src/data.py).
    """
    df = df.dropna(subset=[TARGET])
    if max_minutes is not None:
        df = df[df[TARGET] <= max_minutes]
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hour and day of week in US/Pacific time (created_at is stored in UTC)."""
    df = df.copy()
    local = df["created_at"].dt.tz_localize("UTC").dt.tz_convert("US/Pacific")
    df["hour"] = local.dt.hour
    df["day_of_week"] = local.dt.dayofweek
    return df


# Derived features (avg_item_price_usd, orders_per_dasher, hour, day_of_week) are built in
# build_features() below, so the Streamlit app applies the same logic.
# Imputers, encoders and scalers are fitted inside a sklearn Pipeline on TRAIN data only.


def fix_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """Set logically impossible values to NaN (imputed later in the pipeline)."""
    df = df.copy()
    for c in ["total_onshift_dashers", "total_busy_dashers",
              "total_outstanding_orders", "min_item_price"]:
        df.loc[df[c] < 0, c] = np.nan
    bad = df["min_item_price"] > df["max_item_price"]
    df.loc[bad, ["min_item_price", "max_item_price"]] = np.nan
    return df


NUMERIC_FEATURES = [
    "total_items", "num_distinct_items", "subtotal_usd",
    "min_item_price_usd", "max_item_price_usd", "avg_item_price_usd",
    "total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders",
    "orders_per_dasher", "est_order_place_minutes", "est_drive_minutes",
    "hour", "day_of_week",
]
CATEGORICAL_FEATURES = ["market_id", "order_protocol", "store_primary_category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fixed transformations only: unit conversion, ratios, time features.
    Imputation, rare-category grouping and encoding happen in the sklearn Pipeline.
    Run fix_invalid_values() first."""
    df = add_time_features(df)
    out = pd.DataFrame(index=df.index)
    out["total_items"] = df["total_items"]
    out["num_distinct_items"] = df["num_distinct_items"]
    out["subtotal_usd"] = df["subtotal"] / 100
    out["min_item_price_usd"] = df["min_item_price"] / 100
    out["max_item_price_usd"] = df["max_item_price"] / 100
    out["avg_item_price_usd"] = out["subtotal_usd"] / df["total_items"].where(df["total_items"] > 0)
    out["total_onshift_dashers"] = df["total_onshift_dashers"]
    out["total_busy_dashers"] = df["total_busy_dashers"]
    out["total_outstanding_orders"] = df["total_outstanding_orders"]
    out["orders_per_dasher"] = df["total_outstanding_orders"] / df["total_onshift_dashers"].where(df["total_onshift_dashers"] > 0)
    out["est_order_place_minutes"] = df["estimated_order_place_duration"] / 60
    out["est_drive_minutes"] = df["estimated_store_to_consumer_driving_duration"] / 60
    out["hour"] = df["hour"]
    out["day_of_week"] = df["day_of_week"]
    out["market_id"] = df["market_id"]
    out["order_protocol"] = df["order_protocol"]
    out["store_primary_category"] = df["store_primary_category"]
    return out[FEATURES]


# ---------------- Categorical encoding (fit on TRAIN only) ----------------
import json
import os

RARE_THRESHOLD = 500
CAT_OTHER = "rare_other"
CAT_UNKNOWN = "unknown_category"
SPEC_PATH = "artifacts/category_spec.json"


def _code_labels(series: pd.Series) -> pd.Series:
    """Turn category codes such as 3.0 into the string '3'; keep missing as NaN."""
    return series.map(lambda v: str(int(v)) if pd.notna(v) else np.nan)


def fit_category_spec(X_train: pd.DataFrame, threshold: int = RARE_THRESHOLD) -> dict:
    """Learn which category levels exist. Uses training data only."""
    counts = X_train["store_primary_category"].value_counts()
    return {
        "threshold": threshold,
        "store_primary_category": sorted(counts[counts >= threshold].index.tolist()),
        "market_id": sorted(_code_labels(X_train["market_id"]).dropna().unique().tolist(), key=int),
        "order_protocol": sorted(_code_labels(X_train["order_protocol"]).dropna().unique().tolist(), key=int),
    }


def _dummies(series, name, levels, extra):
    """One-hot with a FIXED column set. Unseen values go to extra[0]; missing -> 'unknown'."""
    s = series.where(series.isin(levels), extra[0])
    s = s.where(series.notna(), CAT_UNKNOWN)
    cat = pd.Categorical(s, categories=list(levels) + list(extra))
    return pd.get_dummies(pd.Series(cat, index=series.index), prefix=name, dtype=float)


def encode(X: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Numeric features + one-hot columns. Same columns, same order, for any input."""
    parts = [
        X[NUMERIC_FEATURES],
        _dummies(_code_labels(X["market_id"]), "market_id", spec["market_id"], [CAT_UNKNOWN]),
        _dummies(_code_labels(X["order_protocol"]), "order_protocol", spec["order_protocol"], [CAT_UNKNOWN]),
        _dummies(X["store_primary_category"], "store_primary_category",
                 spec["store_primary_category"], [CAT_OTHER, CAT_UNKNOWN]),
    ]
    return pd.concat(parts, axis=1)


def encoded_to_original(spec: dict) -> dict:
    """Map every encoded column back to its original input feature (for LIME/SHAP/app)."""
    mapping = {c: c for c in NUMERIC_FEATURES}
    groups = [("market_id", [CAT_UNKNOWN]), ("order_protocol", [CAT_UNKNOWN]),
              ("store_primary_category", [CAT_OTHER, CAT_UNKNOWN])]
    for name, extra in groups:
        for level in list(spec[name]) + extra:
            mapping[f"{name}_{level}"] = name
    return mapping


def save_spec(spec: dict, path: str = SPEC_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(spec, f, indent=2)


def load_spec(path: str = SPEC_PATH) -> dict:
    with open(path) as f:
        return json.load(f)
