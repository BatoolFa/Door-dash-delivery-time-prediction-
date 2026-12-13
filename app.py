"""Streamlit app: DoorDash delivery-time prediction with LIME / SHAP explanations.

The app only LOADS saved artifacts (model, category spec, schema). It never retrains.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import CATEGORICAL_FEATURES, FEATURES, encode, load_spec

ART = Path("artifacts")
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="Delivery time predictor", page_icon="🛵", layout="wide")


# ------------------------------------------------------------------ artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load(ART / "final_model.joblib")
    spec = load_spec(str(ART / "category_spec.json"))
    schema = json.loads((ART / "schema.json").read_text())
    info = json.loads((ART / "model_info.json").read_text())
    return model, spec, schema, info


model, spec, schema, info = load_artifacts()
NUM = schema["numeric_inputs"]


# ------------------------------------------------------------------ validation
def validate(v: dict):
    """Return (errors, warnings). Errors block prediction; warnings do not."""
    errors, warnings = [], []

    # hard limits: observed training range
    for name, r in NUM.items():
        val = v[name]
        if val is None:
            errors.append(f"{name}: a value is required.")
        elif val < 0:
            errors.append(f"{name}: cannot be negative.")
        elif val > r["max"]:
            errors.append(f"{name}: {val:g} is above the largest value seen in training ({r['max']:g}).")
        elif val > r["p99"] or (val < r["p01"] and r["p01"] > 0):
            warnings.append(
                f"{name}: {val:g} is unusual (99% of training orders are between "
                f"{r['p01']:.4g} and {r['p99']:.4g}). The prediction may be less reliable."
            )
    if errors:
        return errors, warnings

    if v["num_distinct_items"] > v["total_items"]:
        errors.append("Number of distinct items cannot exceed total items.")
    if v["min_item_price_usd"] > v["max_item_price_usd"]:
        errors.append("Minimum item price cannot be higher than maximum item price.")
    if v["max_item_price_usd"] > v["subtotal_usd"] > 0:
        warnings.append("Maximum item price is higher than the subtotal. Please double-check.")
    if v["subtotal_usd"] < v["min_item_price_usd"]:
        warnings.append("Subtotal is lower than the minimum item price. Please double-check.")
    if v["total_busy_dashers"] > v["total_onshift_dashers"]:
        warnings.append("More busy dashers than on-shift dashers. This happens in the data but is unusual.")
    lo, hi = schema["valid_hours"]
    if not (lo <= v["hour"] <= hi):
        warnings.append(f"Hour {v['hour']}: training orders only cover {lo}:00-{hi}:00 Pacific time.")
    return errors, warnings


def build_row(v: dict) -> pd.DataFrame:
    """Same 17 original features (and derived columns) as src.preprocessing.build_features."""
    items = v["total_items"]
    onshift = v["total_onshift_dashers"]
    row = {
        "total_items": items,
        "num_distinct_items": v["num_distinct_items"],
        "subtotal_usd": v["subtotal_usd"],
        "min_item_price_usd": v["min_item_price_usd"],
        "max_item_price_usd": v["max_item_price_usd"],
        "avg_item_price_usd": v["subtotal_usd"] / items if items > 0 else np.nan,
        "total_onshift_dashers": onshift,
        "total_busy_dashers": v["total_busy_dashers"],
        "total_outstanding_orders": v["total_outstanding_orders"],
        # undefined when nobody is on shift; the model's imputer handles the NaN
        "orders_per_dasher": v["total_outstanding_orders"] / onshift if onshift > 0 else np.nan,
        "est_order_place_minutes": v["est_order_place_minutes"],
        "est_drive_minutes": v["est_drive_minutes"],
        "hour": v["hour"],
        "day_of_week": v["day_of_week"],
        "market_id": float(v["market_id"]),
        "order_protocol": float(v["order_protocol"]),
        "store_primary_category": v["store_primary_category"],
    }
    return pd.DataFrame([row])[FEATURES]


# ------------------------------------------------------------------ layout
st.title("🛵 Delivery time predictor")
st.caption(
    "Predicts how many minutes a DoorDash order takes from order creation to delivery, "
    "and explains the prediction with LIME and SHAP. "
    f"Model: LightGBM (CV RMSE {info['cv_rmse_mean']:.1f} min). "
    "Trained on orders from 21 Jan - 18 Feb 2015 only."
)

with st.form("order_form"):
    st.subheader("Order")
    c1, c2, c3 = st.columns(3)
    total_items = c1.number_input("Total items", 1, int(NUM["total_items"]["max"]), 3, step=1)
    num_distinct = c2.number_input("Distinct items", 1, int(NUM["num_distinct_items"]["max"]), 2, step=1)
    subtotal = c3.number_input("Subtotal (USD)", 0.0, float(NUM["subtotal_usd"]["max"]), 35.0, step=1.0)
    c1, c2, _ = st.columns(3)
    min_price = c1.number_input("Cheapest item price (USD)", 0.0, float(NUM["min_item_price_usd"]["max"]), 8.0, step=0.5)
    max_price = c2.number_input("Most expensive item price (USD)", 0.0, float(NUM["max_item_price_usd"]["max"]), 15.0, step=0.5)

    st.subheader("Restaurant and market")
    c1, c2, c3 = st.columns(3)
    category = c1.selectbox(
        "Store category", spec["store_primary_category"],
        index=spec["store_primary_category"].index("american"),
    )
    market = c2.selectbox("Market ID", spec["market_id"])
    protocol = c3.selectbox("Order protocol", spec["order_protocol"])

    st.subheader("Dasher supply right now")
    c1, c2, c3 = st.columns(3)
    onshift = c1.number_input("Dashers on shift", 0, int(NUM["total_onshift_dashers"]["max"]), 40, step=1)
    busy = c2.number_input("Busy dashers", 0, int(NUM["total_busy_dashers"]["max"]), 30, step=1)
    outstanding = c3.number_input("Outstanding orders", 0, int(NUM["total_outstanding_orders"]["max"]), 45, step=1)

    st.subheader("Estimates and time")
    c1, c2, c3, c4 = st.columns(4)
    est_place = c1.number_input("Est. order placement (min)", 0.0, float(NUM["est_order_place_minutes"]["max"]), 5.5, step=0.5)
    est_drive = c2.number_input("Est. drive time (min)", 0.0, float(NUM["est_drive_minutes"]["max"]), 10.0, step=0.5)
    hour = c3.number_input("Hour of day (0-23, US Pacific)", 0, 23, 19, step=1)
    day_name = c4.selectbox("Day of week", DAYS, index=4)

    submitted = st.form_submit_button("Predict and explain", type="primary")

if not submitted:
    st.info("Fill in the order details and press **Predict and explain**.")
    st.stop()

values = {
    "total_items": total_items, "num_distinct_items": num_distinct, "subtotal_usd": subtotal,
    "min_item_price_usd": min_price, "max_item_price_usd": max_price,
    "total_onshift_dashers": onshift, "total_busy_dashers": busy,
    "total_outstanding_orders": outstanding,
    "est_order_place_minutes": est_place, "est_drive_minutes": est_drive,
    "hour": int(hour), "day_of_week": DAYS.index(day_name),
    "market_id": market, "order_protocol": protocol, "store_primary_category": category,
}

errors, warnings = validate(values)
for w in warnings:
    st.warning(w)
if errors:
    for e in errors:
        st.error(e)
    st.stop()

row = build_row(values)
encoded = encode(row, spec)[info["feature_columns"]]
pred = float(model.predict(encoded)[0])

st.success("Input is valid.")
m1, m2 = st.columns([1, 2])
m1.metric("Predicted delivery time", f"{pred:.0f} min")
m2.caption(
    f"Typical error of this model is about {info['cv_mae_mean']:.0f} minutes (MAE) on unseen orders, "
    "so treat the number as an estimate, not a promise. The data has no traffic, weather or "
    "restaurant-load information."
)

# ------------------------------------------------------------------ explanations
st.header("Why this prediction?")
try:
    # Person B: expected interface, see README ("Explainability interface").
    from src.explain import explain_lime, explain_shap  # noqa: F401
    explain_ready = True
except ImportError:
    explain_ready = False

if not explain_ready:
    st.info(
        "LIME and SHAP explanations are not connected yet (`src/explain.py` is missing). "
        "This section will show: LIME and SHAP bar charts, LIME fidelity R² and surrogate "
        "prediction, SHAP base value and reconstruction error (in minutes), top-3 agreement, "
        "and a plain-language summary."
    )
else:
    st.info("TODO: render explain_lime(row) / explain_shap(row) results here.")

with st.expander("Model input as the model sees it"):
    st.dataframe(row.T.rename(columns={0: "value"}).astype(str))
