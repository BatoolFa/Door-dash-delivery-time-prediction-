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
import matplotlib.pyplot as plt

from src.explain import explain_both, plain_language_summary


def bar_chart(series: pd.Series, title: str, xlabel: str):
    """Horizontal bars for the 17 original features, largest absolute value on top."""
    s = series.reindex(series.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.barh([f.replace("_", " ") for f in s.index], s.values,
            color=["#d1495b" if v > 0 else "#2e86ab" for v in s.values])
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False)
def run_explanations(row_values: tuple, seed: int):
    return explain_both(pd.DataFrame([dict(zip(FEATURES, row_values))])[FEATURES], seed=seed)


st.header("Why this prediction?")
with st.spinner("Computing LIME and SHAP explanations..."):
    try:
        res = run_explanations(tuple(row.iloc[0].tolist()), 0)
    except Exception as exc:  # keep the prediction visible if the explainers fail
        st.error(f"Explanations could not be computed: {exc}")
        st.stop()

lime, shp = res["lime"], res["shap"]

st.markdown("**Red bars push the predicted time up, blue bars push it down.** "
            "Categorical features (market, protocol, store category) are shown as one bar each.")
c1, c2 = st.columns(2)
with c1:
    st.pyplot(bar_chart(lime["weights"], "LIME: local surrogate weights",
                        "minutes per +1 standard deviation of the feature"))
    st.subheader("LIME diagnostics")
    d1, d2, d3 = st.columns(3)
    d1.metric("Fidelity (R²)", f"{lime['r2_weighted']:.3f}", help="Local weighted R² of the LIME surrogate against the black-box model.")
    d2.metric("Black-box", f"{lime['bb_pred']:.1f} min")
    d3.metric("Surrogate", f"{lime['local_pred']:.1f} min")
    st.caption(f"Fidelity = kernel-weighted local R². Black-box and Surrogate are the two predictions at this order. "
               f"Unweighted R² (every sample counted equally): {lime['r2_unweighted']:.3f}. "
               "The closer the surrogate matches the model, the more you can trust the LIME bars.")
with c2:
    st.pyplot(bar_chart(shp["values"], "SHAP: contribution to this prediction", "minutes"))
    st.subheader("SHAP diagnostics")
    e1, e2, e3 = st.columns(3)
    e1.metric("Baseline", f"{shp['baseline']:.1f} min")
    e2.metric("Reconstructed", f"{shp['reconstructed']:.1f} min")
    e3.metric("Abs. error", f"{shp['abs_error']:.4f}", help="Absolute reconstruction error in minutes: |baseline + sum of SHAP values - model output|.")
    st.caption(f"Baseline = expected value (SHAP). Abs. error = absolute reconstruction error, in minutes. "
               f"Scale: {shp['scale']}. Baseline + sum of SHAP values = reconstructed output.")

st.header("Do LIME and SHAP agree?")
a1, a2, a3 = st.columns(3)
a1.metric("Top-3 agreement", f"{res['top3_agreement']:.2f}")
dir_ag = res["directional_agreement"]
a2.metric("Directional agreement", "n/a" if pd.isna(dir_ag) else f"{dir_ag:.2f}")
a3.metric("Shared top-3", len(res["shared_top3"]))
t1, t2 = st.columns(2)
t1.write("LIME top 3: " + ", ".join(f.replace("_", " ") for f in lime["top3"]))
t2.write("SHAP top 3: " + ", ".join(f.replace("_", " ") for f in shp["top3"]))
st.caption("Top-3 agreement = (features in both top-3 lists, ranked by absolute importance) / 3. "
           "Directional agreement = share of those shared features where LIME and SHAP have the same sign. "
           "Both methods explain the same output (minutes) and are grouped to the 17 input features.")

st.header("In plain language")

LABELS = {
    "total_items": "number of items", "num_distinct_items": "number of different items",
    "subtotal_usd": "order subtotal", "min_item_price_usd": "cheapest item price",
    "max_item_price_usd": "most expensive item price", "avg_item_price_usd": "average item price",
    "total_onshift_dashers": "dashers on shift", "total_busy_dashers": "busy dashers",
    "total_outstanding_orders": "orders waiting to be delivered",
    "orders_per_dasher": "orders per dasher", "est_order_place_minutes": "estimated order placement time",
    "est_drive_minutes": "estimated drive time", "hour": "time of day", "day_of_week": "day of the week",
    "market_id": "market", "order_protocol": "ordering method", "store_primary_category": "type of restaurant",
}


def fmt_value(feature: str, v) -> str:
    """Human-readable value of one input."""
    if pd.isna(v):
        return "not available, so a typical value was used"
    if feature == "day_of_week":
        return DAYS[int(v)]
    if feature == "hour":
        h = int(v)
        return f"{(h % 12) or 12} {'am' if h < 12 else 'pm'}"
    if feature in ("market_id", "order_protocol"):
        return f"{feature.split('_')[0]} {int(v)}"
    if feature == "store_primary_category":
        return str(v)
    if feature.endswith("_usd"):
        return f"${v:.2f}"
    if feature.endswith("_minutes"):
        return f"{v:.1f} min"
    return f"{v:.1f}" if feature == "orders_per_dasher" else f"{v:g}"


@st.cache_resource
def load_context():
    """Training-data summaries saved by src/make_context_stats.py (optional)."""
    path = ART / "context_stats.json"
    return json.loads(path.read_text()) if path.exists() else None


def context_phrase(feature: str, r: pd.Series, ctx) -> str:
    """Short, data-based comparison for one input. Empty when no saved statistic exists."""
    if not ctx or pd.isna(r[feature]):
        return ""
    overall = ctx["overall_mean_minutes"]
    if feature in ("hour", "day_of_week"):
        key = "by_hour" if feature == "hour" else "by_day"
        item = ctx[key].get(str(int(r[feature])))
        if item and item["n"] >= 200:
            when = "at this hour" if feature == "hour" else "on this day"
            return f"; training orders {when} averaged {item['mean']:.0f} min (all orders: {overall:.0f})"
        return "; very few training orders at this hour, so the model has little to learn from"
    med = ctx["numeric_median"].get(feature)
    if med is not None:
        return f"; typical order: {fmt_value(feature, med)}"
    return ""


def plain_explanation(res: dict, r: pd.Series, mae: float, ctx=None) -> str:
    shp, lime = res["shap"], res["lime"]
    pred, base = res["prediction"], shp["baseline"]
    diff = pred - base
    rel = "longer" if diff > 0 else "shorter"
    lines = [f"**The model expects this order to take about {pred:.0f} minutes**, which is "
             + (f"about {abs(diff):.0f} minutes {rel} than" if abs(diff) >= 1 else "about the same as")
             + f" the average order ({base:.0f} minutes). "
             f"Because the model has no traffic or weather information, the real time is typically "
             f"within about {mae:.0f} minutes of this estimate, but can be further off.", "",
             "**What mattered most for this order** (SHAP, in minutes):"]
    vals = shp["values"]
    for f in vals.abs().sort_values(ascending=False).index[:4]:
        eff = vals[f]
        verb = "adds" if eff > 0 else "removes"
        lines.append(f"- **{LABELS[f].capitalize()}** ({fmt_value(f, r[f])}{context_phrase(f, r, ctx)}) {verb} about {abs(eff):.1f} min.")
    rest = vals.drop(vals.abs().sort_values(ascending=False).index[:4]).sum()
    lines.append(f"- All other details together {'add' if rest > 0 else 'remove'} about {abs(rest):.1f} min.")
    n = round(res["top3_agreement"] * 3)
    fid = lime["r2_weighted"]
    fit = "fairly close" if fid >= 0.7 else "only a rough match" if fid >= 0.5 else "a poor match"
    lines += ["", f"**Second opinion (LIME):** a simple model that mimics the real one around this order is {fit} "
              f"(fit score {fid:.2f} out of 1). The two methods share {n} of their 3 biggest factors. "
              + ("They tell a similar story, which makes the main drivers more trustworthy."
                 if n >= 2 and fid >= 0.5 else
                 "They only partly agree, so rely on the SHAP list above, which adds up exactly to the prediction, "
                 "and treat the LIME chart as a rough guide.")]
    if res["imputed_inputs"]:
        lines += ["", "Some inputs were not available and were replaced by typical values: "
                  + ", ".join(LABELS[f] for f in res["imputed_inputs"]) + "."]
    return "\n".join(lines)


st.markdown(plain_explanation(res, row.iloc[0], info["cv_mae_mean"], load_context()))
st.info(
    "**Limitations.** These explanations describe how this model behaves, not what causes delays. "
    "LIME is a local approximation and can change slightly between runs; it is only reliable when its "
    "fidelity R² is high. SHAP depends on the background data it was given. Correlated inputs "
    "(for example dashers and outstanding orders) share credit, and the model was trained on one "
    "month of 2015 data without traffic or weather information."
)

with st.expander("Model input as the model sees it"):
    st.dataframe(row.T.rename(columns={0: "value"}).astype(str))