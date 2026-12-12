"""LIME and SHAP helpers for the delivery-time model (Person B).

Both methods explain the SAME output: the delivery time in MINUTES predicted by the saved
pipeline (median imputer -> LightGBM). Both work on the 65 encoded columns the model uses
and are then mapped back to the 17 original input features with encoded_to_original().

Where each step is in the professor's notes (sajjadhaider.iba.edu.pk/ml)
------------------------------------------------------------------------
LIME, Chapter 19
  * Algorithm (perturb, query the black box, fit a linear model, check local R2): Section 2.13.
  * Perturbed samples are drawn from the training distribution (mean and standard deviation of
    the training columns) and every sample gets a Gaussian kernel weight that decays with its
    distance from the row: Section 2.12, "Relation to the original LIME". The package computes
    exp(-D^2 / (2 w^2)) on standardized columns with default width w = 0.75 * sqrt(p); p is the
    number of columns, here 65. The notes ask us to state this convention, so it is stated here
    and in the report.
  * The surrogate is a linear regression with a complexity penalty (Section 2.12, Omega(g)); the
    lime package uses a ridge penalty (Chapter 15).
  * Fidelity is the local R2 against the black box (Sections 2.6 and 2.14). The brief asks for the
    kernel-weighted R2 (the one the lime package reports). The worked example in Section 2.14
    counts every sample equally. Both are returned.
  * Limitations (zone size, unrealistic samples, correlated features): Section 2.15.
  * Stability across random seeds (coefficient of variation, sign and rank changes): Section 2.17.
SHAP, Chapter 20
  * Background data and baseline: Section 2.1. Algorithm and the local-accuracy check
    (baseline + sum of SHAP values = prediction): Section 2.3, step 5, and Section 2.4.
  * Interventional SHAP ("missing" features filled from the background): Section 2.4.
  * TreeSHAP for the LightGBM model (exact and deterministic): Section 2.5.
  * Mean |SHAP| as the global summary: Sections 2.4 and 2.5. Limitations (background, correlated
    features): Section 2.6.

Implementation settings the notes do not fix (package defaults or our choice)
-----------------------------------------------------------------------------
  * 5000 perturbed samples (the lime default; the notes only say "draw N samples").
  * Continuous (not discretized) features, so the surrogate is linear in the feature values as
    in Sections 2.12 to 2.14. LIME weights are therefore "minutes per +1 standard deviation of
    the training column".
  * SHAP background: 500 random imputed training rows (the notes ask for a representative sample).

Missing values
--------------
LIME cannot take a row containing NaN (its distance calculation stops with "Input contains
NaN"), and its perturbed samples never contain NaN. The pipeline's median imputer is the first
step of the model, so the model treats a NaN as its training median. Both methods are therefore
given the IMPUTED row (model[:-1].transform), which gives exactly the same prediction as the
raw row.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances, r2_score
from sklearn.utils import check_random_state

from src.preprocessing import FEATURES

N_LIME_SAMPLES = 5000
DEFAULT_KERNEL_FACTOR = 0.75  # lime's default: kernel width = 0.75 * sqrt(number of columns)


# ---------------------------------------------------------------- grouping helpers
def impute_rows(model, X_encoded: pd.DataFrame) -> pd.DataFrame:
    """Apply the pipeline's own median imputer (every step except the final LightGBM)."""
    out = model[:-1].transform(X_encoded)
    return pd.DataFrame(out, columns=X_encoded.columns, index=X_encoded.index)


def group_to_original(values: pd.Series, mapping: dict) -> pd.Series:
    """Sum per-encoded-column values (LIME weights or SHAP values) into the 17 original features.

    mapping is encoded_to_original(spec). The result is indexed by the original feature names
    in the project's fixed order.
    """
    grouped = values.groupby(values.index.map(mapping)).sum()
    return grouped.reindex(FEATURES)


# ---------------------------------------------------------------- LIME
def make_lime_explainer(training_data, feature_names, seed: int = 0, kernel_width=None,
                        sample_around_instance: bool = False):
    """Build a LimeTabularExplainer for the 65 encoded columns (regression, continuous)."""
    from lime.lime_tabular import LimeTabularExplainer

    data = np.asarray(training_data, dtype=float)
    width = float(kernel_width) if kernel_width is not None else DEFAULT_KERNEL_FACTOR * np.sqrt(data.shape[1])
    explainer = LimeTabularExplainer(
        data, feature_names=list(feature_names), mode="regression",
        discretize_continuous=False, feature_selection="none",
        kernel_width=width, random_state=seed, sample_around_instance=sample_around_instance,
    )
    explainer.kernel_width_used = width
    return explainer


def lime_explain(model_predict_fn, x_row, training_data, feature_names, seed: int = 0,
                 explainer=None, num_samples: int = N_LIME_SAMPLES, kernel_width=None,
                 sample_around_instance: bool = False):
    """Explain one row with LIME. Returns a dict with:

    weights          pd.Series, one LIME weight per encoded column (minutes per +1 SD)
    r2_weighted      local fidelity R^2 with the kernel weights (what the lime package reports)
    r2_unweighted    local fidelity R^2 counting every sample equally (Chapter 19, Section 2.14)
    local_pred       the local surrogate's prediction at the row (minutes)
    bb_pred          the black box's prediction at the row (minutes)
    intercept        the surrogate's intercept
    check_max_coef_diff   largest difference between the package's weights and a refit by hand
                          (should be ~1e-12; confirms r2_unweighted uses the same fitted model)

    x_row must contain no missing values: pass the imputed row (see the module docstring).
    model_predict_fn must be the whole pipeline's predict (DataFrame in, minutes out); it gets a
    2-D numpy array of encoded rows.
    """
    x = np.asarray(x_row, dtype=float).ravel()
    if np.isnan(x).any():
        raise ValueError("lime_explain needs the imputed row: LIME stops on NaN. "
                         "Use impute_rows(model, X_encoded) first.")
    if explainer is None:
        explainer = make_lime_explainer(training_data, feature_names, seed, kernel_width,
                                        sample_around_instance)
    explainer.random_state = check_random_state(seed)  # same (row, seed) -> same explanation

    recorded = {}

    def recording_predict(samples):
        recorded["samples"] = np.array(samples, copy=True)
        recorded["y"] = np.asarray(model_predict_fn(samples), dtype=float)
        return recorded["y"]

    exp = explainer.explain_instance(x, recording_predict, num_features=x.size, num_samples=num_samples)
    # In regression mode lime stores the true weights under label 1 and a negated copy under
    # label 0 (a classification-compatibility convention), so label 1 is the one to read.
    label = 1
    weights = np.zeros(x.size)
    for idx, w in exp.local_exp[label]:
        weights[idx] = w

    # Refit by hand on the same samples to get the equal-weights R^2 as well.
    samples, y = recorded["samples"], recorded["y"]
    scaled = (samples - explainer.scaler.mean_) / explainer.scaler.scale_
    dist = pairwise_distances(scaled, scaled[0].reshape(1, -1), metric="euclidean").ravel()
    kw = explainer.kernel_width_used
    sample_w = np.sqrt(np.exp(-(dist ** 2) / kw ** 2))  # = exp(-d^2 / (2 w^2))
    ridge = Ridge(alpha=1, fit_intercept=True, random_state=explainer.base.random_state)
    ridge.fit(scaled, y, sample_weight=sample_w)

    return {
        "weights": pd.Series(weights, index=list(feature_names)),
        "r2_weighted": float(exp.score),
        "r2_unweighted": float(r2_score(y, ridge.predict(scaled))),
        "local_pred": float(exp.local_pred[0]),
        "bb_pred": float(exp.predicted_value),
        "intercept": float(exp.intercept[label]),
        "check_max_coef_diff": float(np.abs(ridge.coef_ - weights).max()),
        "kernel_width": float(kw),
        "n_samples": int(num_samples),
    }


# ---------------------------------------------------------------- SHAP
def make_shap_explainer(tree_model, background: pd.DataFrame):
    """TreeSHAP with interventional background data (Chapter 20, Sections 2.4 and 2.5).

    tree_model is the LightGBM step (model[-1]); background is a sample of IMPUTED training rows.
    """
    import shap

    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.TreeExplainer(tree_model, masker, feature_perturbation="interventional")


def shap_explain(explainer, x_row, feature_names, black_box_pred=None):
    """Explain one (imputed) row with TreeSHAP. Returns a dict with:

    shap_values     pd.Series, one SHAP value per encoded column (minutes)
    baseline        expected value: average prediction over the background rows (minutes)
    reconstructed   baseline + sum of the SHAP values (minutes)
    abs_error       |reconstructed - black-box prediction| (local accuracy check)
    black_box_pred  the model's prediction for the row (minutes)
    """
    x = pd.DataFrame([np.asarray(x_row, dtype=float).ravel()], columns=list(feature_names))
    values = explainer.shap_values(x, check_additivity=False)[0]
    baseline = float(np.ravel(explainer.expected_value)[0])
    reconstructed = baseline + float(values.sum())
    if black_box_pred is None:
        black_box_pred = float(explainer.model.original_model.predict(x.values)[0])
    return {
        "shap_values": pd.Series(values, index=list(feature_names)),
        "baseline": baseline,
        "reconstructed": reconstructed,
        "abs_error": abs(reconstructed - float(black_box_pred)),
        "black_box_pred": float(black_box_pred),
    }


# ---------------------------------------------------------------- agreement between the two
def top3(values) -> list:
    """The three features with the largest absolute value (ties broken by feature order)."""
    s = pd.Series(values).astype(float)
    order = s.abs().sort_values(ascending=False, kind="mergesort").index
    return list(order[:3])


def top3_agreement(lime_weights, shap_values) -> float:
    """Rank by absolute importance; count overlap of top-3 lists; divide by 3."""
    return len(set(top3(lime_weights)) & set(top3(shap_values))) / 3.0


def directional_agreement(lime_weights, shap_values, shared_features) -> float:
    """Share of shared top-3 features whose sign agrees between LIME and SHAP.

    NaN when the two top-3 lists share no feature (nothing to compare).
    """
    shared = list(shared_features)
    if not shared:
        return float("nan")
    lime_w, shap_v = pd.Series(lime_weights), pd.Series(shap_values)
    same = [np.sign(lime_w[f]) == np.sign(shap_v[f]) for f in shared]
    return float(np.mean(same))


def shared_top3(lime_weights, shap_values) -> list:
    """Features that are in both top-3 lists (in LIME order)."""
    other = set(top3(shap_values))
    return [f for f in top3(lime_weights) if f in other]


# ---------------------------------------------------------------- LIME stability (Chapter 19, Section 2.17)
def stability_metrics(weights_by_seed: pd.DataFrame) -> dict:
    """Summarise how much LIME changes when only the random seed changes.

    weights_by_seed: rows = seeds, columns = the 17 original features (grouped LIME weights).
    Chapter 19, Section 2.17: coefficient of variation (sample SD / |mean|) of the weights, sign
    changes, and changes in the rank of the top features.
    """
    tops = [top3(weights_by_seed.loc[s]) for s in weights_by_seed.index]
    first = tops[0]
    pair_overlaps = [len(set(tops[i]) & set(tops[j])) / 3.0
                     for i in range(len(tops)) for j in range(i + 1, len(tops))]
    mean, sd = weights_by_seed.mean(), weights_by_seed.std(ddof=1)
    cv = (sd / mean.abs()).replace([np.inf, -np.inf], np.nan)
    signs = np.sign(weights_by_seed[first])
    return {
        "top1_same_all_seeds": bool(len({t[0] for t in tops}) == 1),
        "top3_set_same_all_seeds": bool(len({frozenset(t) for t in tops}) == 1),
        "top3_overlap_mean": float(np.mean(pair_overlaps)),
        "top3_sign_stable_share": float((signs.nunique() == 1).mean()),
        "cv_top3_mean": float(cv[first].mean()),
        "cv_top1": float(cv[first[0]]),
        "top1_feature_seed0": first[0],
    }


# ================================================================ app interface (saved artifacts only)
# The Streamlit app calls explain_lime(row), explain_shap(row) or explain_both(row) with the user's
# single observation: a one-row DataFrame of the 17 ORIGINAL features, exactly what the app's
# build_row() produces. Nothing is trained or re-fitted: the model, the category spec and
# artifacts/explainer_artifacts.joblib are loaded from disk. Create that last file once with
#     python -m src.make_explainer_artifacts
ROOT = Path(__file__).resolve().parent.parent
EXPLAINER_ARTIFACTS = ROOT / "artifacts" / "explainer_artifacts.joblib"
SHAP_BACKGROUND_SIZE = 500
SHAP_BACKGROUND_SEED = 0
OUTPUT_SCALE = "minutes (the raw regression output of the LightGBM pipeline)"


def save_explainer_artifacts(model, X_train_encoded: pd.DataFrame, path=EXPLAINER_ARTIFACTS):
    """Save what LIME and SHAP need from the training data, so the app never reads the data file.

    LIME (as configured here) only uses the mean and standard deviation of each of the 65 encoded
    training columns; SHAP uses a random sample of imputed training rows as background data.
    """
    import joblib

    cols = list(X_train_encoded.columns)
    lime_ex = make_lime_explainer(X_train_encoded.values, cols, seed=0)
    imputed = impute_rows(model, X_train_encoded)
    pick = np.random.RandomState(SHAP_BACKGROUND_SEED).choice(len(imputed), SHAP_BACKGROUND_SIZE, replace=False)
    artifacts = {
        "columns": cols,
        "lime_means": lime_ex.scaler.mean_, "lime_stds": lime_ex.scaler.scale_,
        "kernel_width": lime_ex.kernel_width_used,
        "shap_background": imputed.iloc[pick].reset_index(drop=True),
        "n_training_rows": int(len(X_train_encoded)),
    }
    joblib.dump(artifacts, path)
    return artifacts


@lru_cache(maxsize=1)
def _runtime():
    """Load the frozen model, the category spec and the explainer artifacts once per process."""
    import joblib
    from src.preprocessing import encoded_to_original, load_spec

    model = joblib.load(ROOT / "artifacts" / "final_model.joblib")
    spec = load_spec()
    art = joblib.load(EXPLAINER_ARTIFACTS)
    # Two points, mean - std and mean + std, give a scaler with exactly the saved mean and std.
    stub = np.vstack([art["lime_means"] - art["lime_stds"], art["lime_means"] + art["lime_stds"]])
    return {"model": model, "spec": spec, "mapping": encoded_to_original(spec), "cols": art["columns"],
            "lime_stub": stub, "kernel_width": art["kernel_width"],
            "shap": make_shap_explainer(model[-1], art["shap_background"])}


def _prepare(row: pd.DataFrame):
    from src.preprocessing import encode

    rt = _runtime()
    encoded = encode(row, rt["spec"])[rt["cols"]]
    prediction = float(rt["model"].predict(encoded)[0])
    imputed = impute_rows(rt["model"], encoded).iloc[0].values  # same prediction, no missing values
    return rt, imputed, prediction


def explain_lime(row: pd.DataFrame, seed: int = 0, num_samples: int = N_LIME_SAMPLES) -> dict:
    """LIME explanation of one observation (one-row DataFrame of the 17 original features).

    weights          pd.Series over the 17 original features (one-hot columns summed), in minutes per
                     +1 standard deviation of the feature
    r2_weighted      local fidelity, kernel-weighted (what the brief asks to show)
    r2_unweighted    the same fit with every sample counted equally
    local_pred       the local surrogate's prediction at the observation (minutes)
    bb_pred          the black-box prediction at the observation (minutes)
    """
    rt, x, _ = _prepare(row)
    # A fresh explainer per call (cheap) keeps concurrent app sessions from sharing a random state.
    explainer = make_lime_explainer(rt["lime_stub"], rt["cols"], seed=seed, kernel_width=rt["kernel_width"])
    predict_fn = lambda a: rt["model"].predict(pd.DataFrame(a, columns=rt["cols"]))  # noqa: E731
    r = lime_explain(predict_fn, x, rt["lime_stub"], rt["cols"], seed=seed, explainer=explainer, num_samples=num_samples)
    grouped = group_to_original(r["weights"], rt["mapping"])
    return {"weights": grouped, "weights_encoded": r["weights"], "r2_weighted": r["r2_weighted"],
            "r2_unweighted": r["r2_unweighted"], "local_pred": r["local_pred"], "bb_pred": r["bb_pred"],
            "intercept": r["intercept"], "kernel_width": r["kernel_width"], "seed": seed,
            "unit": "minutes per +1 standard deviation of the feature (one-hot columns summed)",
            "top3": top3(grouped)}


def explain_shap(row: pd.DataFrame) -> dict:
    """SHAP explanation of one observation, on the same output (minutes) as explain_lime.

    values          pd.Series over the 17 original features (one-hot columns summed), in minutes
    baseline        SHAP expected value (average prediction over the background rows), minutes
    reconstructed   baseline + sum of the SHAP values, minutes
    abs_error       |reconstructed - black-box prediction|, minutes
    """
    rt, x, prediction = _prepare(row)
    r = shap_explain(rt["shap"], x, rt["cols"], black_box_pred=prediction)
    grouped = group_to_original(r["shap_values"], rt["mapping"])
    return {"values": grouped, "values_encoded": r["shap_values"], "baseline": r["baseline"],
            "reconstructed": r["reconstructed"], "abs_error": r["abs_error"],
            "black_box_pred": r["black_box_pred"], "scale": OUTPUT_SCALE, "top3": top3(grouped)}


def explain_both(row: pd.DataFrame, seed: int = 0) -> dict:
    """LIME and SHAP for the same observation, plus the agreement between them."""
    lime, shap_r = explain_lime(row, seed=seed), explain_shap(row)
    shared = shared_top3(lime["weights"], shap_r["values"])
    missing = [c for c in row.columns if pd.isna(row.iloc[0][c])]
    return {"prediction": shap_r["black_box_pred"], "lime": lime, "shap": shap_r,
            "top3_agreement": top3_agreement(lime["weights"], shap_r["values"]),
            "shared_top3": shared,
            "directional_agreement": directional_agreement(lime["weights"], shap_r["values"], shared),
            "imputed_inputs": missing}


def _fidelity_word(r2: float) -> str:
    """Chapter 19, Section 2.6 bands for the local R^2."""
    if r2 >= 0.9:
        return "excellent"
    if r2 >= 0.7:
        return "good"
    if r2 >= 0.5:
        return "moderate, so treat it with caution"
    return "poor, so do not rely on it"


def plain_language_summary(result: dict, typical_error_minutes=None) -> str:
    """A short explanation for a non-technical user, built from explain_both()'s result."""
    name = lambda f: f.replace("_", " ")  # noqa: E731
    shap_r, lime = result["shap"], result["lime"]
    v = shap_r["values"]
    up = [name(f) for f in v[v > 0].sort_values(ascending=False).index[:2]]
    down = [name(f) for f in v[v < 0].sort_values().index[:2]]
    text = [f"The model estimates this delivery will take about {result['prediction']:.0f} minutes. "
            f"A typical order in the data takes about {shap_r['baseline']:.0f} minutes."]
    if typical_error_minutes:
        text.append(f"On unseen orders the estimate is typically off by about {typical_error_minutes:.0f} minutes, "
                    "because the data has no traffic, weather or restaurant-load information.")
    if up:
        text.append("The details that pushed this estimate up the most were " + " and ".join(up) + ".")
    if down:
        text.append("The details that pulled it down the most were " + " and ".join(down) + ".")
    text.append(f"LIME describes how the estimate would change if a detail changed a little around this order; "
                f"its simple local model matches the real model at a fit score of {lime['r2_weighted']:.2f}, which is "
                f"{_fidelity_word(lime['r2_weighted'])}. SHAP shows how much each detail moved this particular estimate. "
                f"The two methods agree on {round(result['top3_agreement'] * 3)} of their 3 most important details; "
                "they ask slightly different questions, so they need not agree.")
    if result["imputed_inputs"]:
        text.append("Some inputs were missing and were replaced by typical values: "
                    + ", ".join(name(f) for f in result["imputed_inputs"]) + ".")
    text.append("These charts show what the model relies on, not what actually causes a delay.")
    return " ".join(text)
