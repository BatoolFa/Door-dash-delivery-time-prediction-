"""Explanation evaluation for Project 2 (Person B). Run from the repository root:

    python -m src.run_explanations

It never trains or tunes anything: the saved model is loaded and frozen. It explains 30 randomly
selected TEST rows (the number fixed by the project brief) with LIME (Chapter 19) and SHAP
(Chapter 20) and writes:

    experiments/explanations/   CSV tables and summary.json
    report/figures/             PNG figures for the report

Evaluation rows: the first 30 of a fixed random permutation of the test rows (seed 42). A further
10 rows from the same permutation (positions 50 to 59, NOT in the evaluation set) are used only
for the LIME kernel-width sensitivity check.
"""
import argparse
import json
import os
import platform
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import prepare_data  # noqa: E402
from src.explain import (  # noqa: E402
    N_LIME_SAMPLES, directional_agreement, group_to_original, impute_rows, lime_explain,
    make_lime_explainer, make_shap_explainer, shap_explain, shared_top3, stability_metrics,
    top3, top3_agreement,
)
from src.preprocessing import FEATURES, encode, encoded_to_original, load_spec  # noqa: E402

warnings.filterwarnings("ignore")

PERM_SEED = 42            # which test rows are explained
N_EVAL = 30               # rows explained (fixed by the project brief)
N_TUNE = 10               # extra rows, only for the kernel-width sensitivity check
TUNE_START = 50           # position in the permutation, so these rows are never in the evaluation set
BACKGROUND_SIZE = 500     # imputed training rows used as SHAP background
BACKGROUND_SEED = 0
LIME_SEEDS = (0, 1, 2, 3, 4)
DASHER_COLS = ["total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders", "orders_per_dasher"]
COUNT_COLS = ["total_items", "num_distinct_items", "total_onshift_dashers",
              "total_busy_dashers", "total_outstanding_orders"]


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    raise TypeError(type(o))


def _stats(s: pd.Series) -> dict:
    s = s.dropna()
    return {"mean": float(s.mean()), "median": float(s.median()), "min": float(s.min()), "max": float(s.max()),
            "n": int(len(s))}


def set_summary(df: pd.DataFrame) -> dict:
    """Aggregate the per-row table for one set of evaluation rows."""
    shared_counts = df["n_shared_top3"]
    out = {
        "n_rows": int(len(df)),
        "lime_r2_weighted": _stats(df["lime_r2_weighted"]),
        "lime_r2_unweighted": _stats(df["lime_r2_unweighted"]),
        "lime_share_r2_weighted_ge_0.7": float((df["lime_r2_weighted"] >= 0.7).mean()),
        "lime_share_r2_weighted_ge_0.5": float((df["lime_r2_weighted"] >= 0.5).mean()),
        "lime_abs_gap_minutes": _stats(df["lime_gap"].abs()),
        "shap_abs_error": _stats(df["shap_abs_error"]),
        "top3_agreement": _stats(df["top3_agreement"]),
        "directional_agreement": _stats(df["directional_agreement"]),
        "top3_agreement_mean": float(df["top3_agreement"].mean()),
        "top3_overlap_counts": {str(k): int((shared_counts == k).sum()) for k in range(4)},
        "directional_agreement_mean_over_defined_rows": float(df["directional_agreement"].mean()),
        "directional_undefined_rows": int(df["directional_agreement"].isna().sum()),
        "directional_pooled": (float((df["n_sign_agree"].sum()) / shared_counts.sum())
                               if shared_counts.sum() > 0 else None),
        "n_shared_features_total": int(shared_counts.sum()),
        "rows_with_missing_dasher_values": int(df["missing_dasher"].sum()),
        "lime_distinct_top3_sets": len({frozenset(t.split(" | ")) for t in df["lime_top3"]}),
        "shap_distinct_top3_sets": len({frozenset(t.split(" | ")) for t in df["shap_top3"]}),
    }
    for name, mask in (("with_missing_dasher", df["missing_dasher"]), ("complete_rows", ~df["missing_dasher"])):
        part = df[mask]
        out[name] = ({"n_rows": int(len(part)),
                      "lime_r2_weighted_mean": float(part["lime_r2_weighted"].mean()),
                      "top3_agreement_mean": float(part["top3_agreement"].mean()),
                      "directional_agreement_mean": (float(part["directional_agreement"].mean())
                                                     if part["directional_agreement"].notna().any() else None)}
                     if len(part) else {"n_rows": 0})
    return out


def case_figure(path, title, lime_g, shap_g, baseline, pred):
    order = shap_g.abs().sort_values().index  # ascending, so the largest sits at the top of barh
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    for ax, vals, label, tops in (
        (axes[0], lime_g, "LIME weight\n(minutes per +1 SD of the column, summed over one-hot columns)", top3(lime_g)),
        (axes[1], shap_g, f"SHAP value (minutes)\nbaseline {baseline:.1f} min  ->  prediction {pred:.1f} min", top3(shap_g)),
    ):
        v = vals.reindex(order)
        ax.barh(range(len(v)), v.values, color=["#d1603d" if x > 0 else "#3d7ab5" for x in v.values])
        ax.set_yticks(range(len(v)))
        ax.set_yticklabels(v.index, fontsize=9)
        for tick in ax.get_yticklabels():
            if tick.get_text() in tops:
                tick.set_fontweight("bold")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(label, fontsize=9)
    axes[0].set_title("LIME (local surrogate)", fontsize=11)
    axes[1].set_title("SHAP (TreeSHAP)", fontsize=11)
    fig.suptitle(title + "\nred = pushes delivery time up, blue = pushes it down, bold = top-3 of that method", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(skip_sensitivity: bool = False, out_dir: str = "experiments/explanations",
         fig_dir: str = "report/figures"):
    t_start = time.time()
    n_main = N_EVAL
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # ---------------------------------------------------------------- load frozen artifacts
    X_train, y_train, X_test, y_test = prepare_data()
    assert X_train.shape == (157823, 17) and X_test.shape == (39460, 17), "data split differs from Person A's"
    spec = load_spec()
    model = joblib.load("artifacts/final_model.joblib")
    lgbm = model[-1]
    Xtr, Xte = encode(X_train, spec), encode(X_test, spec)
    cols = list(Xtr.columns)
    mapping = encoded_to_original(spec)
    predict_fn = lambda a: model.predict(pd.DataFrame(a, columns=cols))  # whole pipeline, minutes  # noqa: E731

    test_pred = model.predict(Xte)
    test_rmse = float(np.sqrt(np.mean((y_test.values - test_pred) ** 2)))
    print(f"model reproduces test RMSE {test_rmse:.3f} (Person A: 14.268)")

    # ---------------------------------------------------------------- evaluation rows
    perm = np.random.RandomState(PERM_SEED).permutation(len(Xte))
    eval_pos, tune_pos = perm[:N_EVAL], perm[TUNE_START:TUNE_START + N_TUNE]
    sub = Xte.iloc[eval_pos]
    sub_imp = impute_rows(model, sub)
    ids = list(range(N_EVAL))
    raw17 = X_test.iloc[eval_pos].copy()
    meta = pd.DataFrame({
        "rank": ids, "test_index": sub.index,
        "actual_minutes": y_test.iloc[eval_pos].values, "predicted_minutes": test_pred[eval_pos],
        "n_missing_features": raw17.isna().sum(axis=1).values,
        "missing_dasher": raw17[DASHER_COLS].isna().any(axis=1).values,
    })
    meta["residual"] = meta["actual_minutes"] - meta["predicted_minutes"]
    pd.concat([meta.reset_index(drop=True), raw17.reset_index(drop=True)], axis=1).to_csv(
        f"{out_dir}/eval_rows.csv", index=False)
    assert np.allclose(lgbm.predict(sub_imp), meta["predicted_minutes"]), "imputed row must give the same prediction"

    # ---------------------------------------------------------------- SHAP
    Xtr_imp = impute_rows(model, Xtr)
    background = Xtr_imp.iloc[np.random.RandomState(BACKGROUND_SEED).choice(len(Xtr_imp), BACKGROUND_SIZE, replace=False)]
    shap_ex = make_shap_explainer(lgbm, background)
    full_train_mean = float(lgbm.predict(Xtr_imp).mean())
    shap_rows, shap_grouped = [], []
    for i in ids:
        r = shap_explain(shap_ex, sub_imp.iloc[i].values, cols, black_box_pred=meta.loc[i, "predicted_minutes"])
        shap_rows.append(r)
        shap_grouped.append(group_to_original(r["shap_values"], mapping))
    shap_g = pd.DataFrame(shap_grouped, index=ids)
    again = [shap_explain(shap_ex, sub_imp.iloc[i].values, cols)["shap_values"].values for i in range(3)]
    shap_deterministic = all(np.array_equal(again[i], shap_rows[i]["shap_values"].values) for i in range(3))
    print(f"SHAP done: baseline {shap_rows[0]['baseline']:.2f} (full-train mean {full_train_mean:.2f}), "
          f"max reconstruction error {max(r['abs_error'] for r in shap_rows):.1e}")

    # ---------------------------------------------------------------- LIME (main run: seed 0)
    lime_ex = make_lime_explainer(Xtr.values, cols, seed=0)
    lime_runs = {}  # (row, seed) -> result dict
    lime_g_by_seed = {s: {} for s in LIME_SEEDS}
    t0 = time.time()
    for s in LIME_SEEDS:
        for i in ids:
            r = lime_explain(predict_fn, sub_imp.iloc[i].values, Xtr.values, cols, seed=s, explainer=lime_ex)
            lime_runs[(i, s)] = r
            lime_g_by_seed[s][i] = group_to_original(r["weights"], mapping)
        print(f"LIME seed {s} done ({time.time() - t0:.0f}s)")
    lime_g = pd.DataFrame(lime_g_by_seed[0]).T.loc[ids]

    # ---------------------------------------------------------------- per-row results
    rows = []
    for i in ids:
        r, sg, lg = lime_runs[(i, 0)], shap_g.loc[i], lime_g.loc[i]
        shared = shared_top3(lg, sg)
        rows.append({
            "rank": i,
            "bb_pred": meta.loc[i, "predicted_minutes"], "lime_pred": r["local_pred"],
            "lime_gap": r["local_pred"] - meta.loc[i, "predicted_minutes"],
            "lime_r2_weighted": r["r2_weighted"], "lime_r2_unweighted": r["r2_unweighted"],
            "lime_refit_diff": r["check_max_coef_diff"],
            "shap_baseline": shap_rows[i]["baseline"], "shap_reconstructed": shap_rows[i]["reconstructed"],
            "shap_abs_error": shap_rows[i]["abs_error"],
            "top3_agreement": top3_agreement(lg, sg), "n_shared_top3": len(shared),
            "directional_agreement": directional_agreement(lg, sg, shared),
            "n_sign_agree": int(sum(np.sign(lg[f]) == np.sign(sg[f]) for f in shared)),
            "lime_top3": " | ".join(top3(lg)), "shap_top3": " | ".join(top3(sg)),
            "missing_dasher": bool(meta.loc[i, "missing_dasher"]), "n_missing_features": int(meta.loc[i, "n_missing_features"]),
        })
    res = pd.DataFrame(rows)
    res.to_csv(f"{out_dir}/per_row_results.csv", index=False)
    lime_g.to_csv(f"{out_dir}/lime_weights_grouped.csv", index_label="rank")
    shap_g.to_csv(f"{out_dir}/shap_values_grouped.csv", index_label="rank")

    # ---------------------------------------------------------------- stability (5 seeds, Chapter 19 2.17)
    stab_rows, long_rows = [], []
    for i in ids:
        wbs = pd.DataFrame({s: lime_g_by_seed[s][i] for s in LIME_SEEDS}).T
        m = stability_metrics(wbs)
        m["rank"] = i
        m["r2_weighted_range"] = max(lime_runs[(i, s)]["r2_weighted"] for s in LIME_SEEDS) - min(
            lime_runs[(i, s)]["r2_weighted"] for s in LIME_SEEDS)
        stab_rows.append(m)
        for s in LIME_SEEDS:
            long_rows.append({"rank": i, "seed": s, "r2_weighted": lime_runs[(i, s)]["r2_weighted"],
                              "local_pred": lime_runs[(i, s)]["local_pred"], **wbs.loc[s].to_dict()})
    stab = pd.DataFrame(stab_rows)
    stab.to_csv(f"{out_dir}/lime_stability_per_row.csv", index=False)
    pd.DataFrame(long_rows).to_csv(f"{out_dir}/lime_stability_long.csv", index=False)

    def overlap(a, b):
        return len(set(top3(a)) & set(top3(b))) / 3.0


    # ---------------------------------------------------------------- diagnostics on LIME's perturbations
    rec = {}
    lime_ex.random_state = np.random.RandomState(0)
    lime_ex.explain_instance(sub_imp.iloc[0].values, lambda a: (rec.__setitem__("a", np.array(a)) or predict_fn(a)),
                             num_features=65, num_samples=N_LIME_SAMPLES)
    samples = pd.DataFrame(rec["a"], columns=cols)
    kw = lime_ex.kernel_width_used
    onehot = [c for c in cols if mapping[c] in ("market_id", "order_protocol", "store_primary_category")]
    perturbation = {
        "n_samples": int(len(samples)), "contains_nan": int(samples.isna().sum().sum()),
        "share_samples_with_a_negative_count": float((samples[COUNT_COLS] < 0).any(axis=1).mean()),
        "share_onehot_values_not_0_or_1": float((~samples[onehot].isin([0.0, 1.0])).to_numpy().mean()),
        "kernel_width": float(kw),
    }

    # ---------------------------------------------------------------- kernel-width sensitivity (held-aside rows)
    sens = []
    if not skip_sensitivity:
        tsub_imp = impute_rows(model, Xte.iloc[tune_pos])
        tshap = [group_to_original(shap_explain(shap_ex, tsub_imp.iloc[i].values, cols)["shap_values"], mapping)
                 for i in range(N_TUNE)]
        base_w = 0.75 * np.sqrt(len(cols))
        for name, around, width in (("default (global sampling)", False, base_w), ("global sampling", False, 4.0),
                                    ("global sampling", False, 3.0), ("global sampling", False, 2.5),
                                    ("sampled around the row", True, base_w), ("sampled around the row", True, 3.0)):
            ex = make_lime_explainer(Xtr.values, cols, 0, width, around)
            runs = [[lime_explain(predict_fn, tsub_imp.iloc[i].values, Xtr.values, cols, seed=s, explainer=ex)
                     for s in (0, 1)] for i in range(N_TUNE)]
            gw = [[group_to_original(r["weights"], mapping) for r in pair] for pair in runs]
            sens.append({
                "setting": name, "kernel_width": round(float(width), 2),
                "median_r2_weighted": float(np.median([p[0]["r2_weighted"] for p in runs])),
                "median_r2_unweighted": float(np.median([p[0]["r2_unweighted"] for p in runs])),
                "median_abs_gap_minutes": float(np.median([abs(p[0]["local_pred"] - p[0]["bb_pred"]) for p in runs])),
                "top3_overlap_between_two_seeds": float(np.mean([overlap(g[0], g[1]) for g in gw])),
                "top3_agreement_with_shap": float(np.mean([top3_agreement(gw[i][0], tshap[i]) for i in range(N_TUNE)])),
            })
            print(f"sensitivity {name} w={width:.2f} done")
        pd.DataFrame(sens).to_csv(f"{out_dir}/lime_kernel_sensitivity.csv", index=False)

    # ---------------------------------------------------------------- case studies (rules fixed in advance)
    main = res.copy()
    main["_dir"] = main["directional_agreement"].fillna(-1.0)
    cases = {}
    # Brief case 1: high LIME fidelity with strong agreement
    best = main[main["top3_agreement"] == main["top3_agreement"].max()].sort_values("lime_r2_weighted", ascending=False)
    cases["agree"] = int(best.iloc[0]["rank"])
    # Brief case 3: substantial disagreement
    rest = main[~main["rank"].isin(cases.values())]
    cases["disagree"] = int(rest.sort_values(["top3_agreement", "_dir", "lime_r2_weighted"]).iloc[0]["rank"])
    # Brief case 2: low LIME fidelity
    rest = main[~main["rank"].isin(cases.values())]
    cases["low_fidelity"] = int(rest.sort_values("lime_r2_weighted").iloc[0]["rank"])
    # Extra (handoff pitfall 4): a row whose dasher values were missing
    rest = main[~main["rank"].isin(cases.values()) & main["missing_dasher"]]
    if len(rest):
        cases["missing_dasher"] = int(rest.sort_values("lime_r2_weighted").iloc[0]["rank"])
    rules = {
        "agree": "among the rows with the highest top-3 agreement observed, the highest LIME weighted R2 "
                 "(no row reaches R2 0.7, so 'high' is relative)",
        "disagree": "lowest top-3 agreement, ties broken by lowest directional agreement (undefined counts as lowest), "
                    "then by lowest LIME weighted R2",
        "low_fidelity": "lowest LIME weighted R2 among the rows not already chosen",
        "missing_dasher": "extra case: among rows whose dasher columns were missing (imputed), the one with the lowest LIME weighted R2",
    }
    case_out = {}
    for kind, i in cases.items():
        r = res[res["rank"] == i].iloc[0]
        lg, sg = lime_g.loc[i], shap_g.loc[i]
        fpath = f"{fig_dir}/fig_case_{kind}.png"
        case_figure(fpath, f"Case '{kind}': evaluation row {i} (test index {meta.loc[i, 'test_index']}), "
                    f"actual {meta.loc[i, 'actual_minutes']:.1f} min", lg, sg, r["shap_baseline"], r["bb_pred"])
        case_out[kind] = {
            "rule": rules[kind], "rank": i, "test_index": int(meta.loc[i, "test_index"]),
            "actual_minutes": float(meta.loc[i, "actual_minutes"]), "bb_pred": float(r["bb_pred"]),
            "lime_pred": float(r["lime_pred"]), "lime_r2_weighted": float(r["lime_r2_weighted"]),
            "lime_r2_unweighted": float(r["lime_r2_unweighted"]),
            "shap_baseline": float(r["shap_baseline"]), "top3_agreement": float(r["top3_agreement"]),
            "directional_agreement": None if np.isnan(r["directional_agreement"]) else float(r["directional_agreement"]),
            "lime_top3": top3(lg), "shap_top3": top3(sg), "missing_dasher": bool(r["missing_dasher"]),
            "features": {k: (None if pd.isna(v) else (v if isinstance(v, str) else float(v)))
                         for k, v in raw17.iloc[i].items()},
            "lime_weights": {k: float(v) for k, v in lg.items()}, "shap_values": {k: float(v) for k, v in sg.items()},
            "figure": fpath,
        }

    # ---------------------------------------------------------------- other figures
    m_ids = list(range(n_main))
    mean_abs = shap_g.loc[m_ids].abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(mean_abs.index, mean_abs.values, color="#3d7ab5")
    ax.set_xlabel("mean |SHAP value| in minutes")
    ax.set_title(f"Global SHAP importance over {n_main} evaluation rows\n(17 original features)")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_shap_global_bar.png", dpi=140); plt.close(fig)

    ordr = main.sort_values("lime_r2_weighted").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(ordr))
    ax.bar(x - 0.2, ordr["lime_r2_weighted"], 0.4, label="weighted R2 (kernel weights)", color="#3d7ab5")
    ax.bar(x + 0.2, ordr["lime_r2_unweighted"], 0.4, label="R2 with equal weights", color="#9bbad6")
    ax.axhline(0.7, color="green", ls="--", lw=1, label="0.7 (Chapter 19: below this, do not trust)")
    ax.axhline(0.5, color="red", ls="--", lw=1, label="0.5 (below this: poor)")
    ax.set_xticks([]); ax.set_xlabel(f"{n_main} evaluation rows, sorted"); ax.set_ylabel("LIME local fidelity R2")
    ax.set_ylim(0, 1); ax.legend(fontsize=8, loc="upper left"); ax.set_title("LIME local fidelity per row")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_lime_fidelity.png", dpi=140); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    counts = main["n_shared_top3"].value_counts().reindex(range(4), fill_value=0)
    axes[0].bar([str(k) for k in counts.index], counts.values, color="#3d7ab5")
    axes[0].set_xlabel("features shared by the LIME and SHAP top-3 lists"); axes[0].set_ylabel("rows")
    axes[0].set_title("Top-3 agreement")
    agree_n, tot = int(main["n_sign_agree"].sum()), int(main["n_shared_top3"].sum())
    axes[1].bar(["same sign", "opposite sign"], [agree_n, tot - agree_n], color=["#3d7ab5", "#d1603d"])
    axes[1].set_ylabel("shared top-3 features"); axes[1].set_title("Directional agreement")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_agreement.png", dpi=140); plt.close(fig)

    ci = cases["agree"]
    wbs = pd.DataFrame({s: lime_g_by_seed[s][ci] for s in LIME_SEEDS}).T
    order = wbs.abs().mean().sort_values(ascending=False).index[:8]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.boxplot([wbs[f].values for f in order], tick_labels=list(order), orientation="vertical")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("LIME weight (minutes per +1 SD)"); ax.tick_params(axis="x", rotation=30)
    ax.set_title(f"LIME stability: evaluation row {ci}, 5 random seeds, 8 largest features")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_lime_stability.png", dpi=140); plt.close(fig)

    # ---------------------------------------------------------------- summary.json
    import lightgbm, lime, shap, sklearn
    summary = {
        "config": {
            "evaluation_rows_total": N_EVAL, "main_set_size": n_main, "row_selection": f"random permutation of test rows, seed {PERM_SEED}",
            "lime": {"package": f"lime {lime.__version__ if hasattr(lime, '__version__') else '0.2.0.1'}", "mode": "regression",
                     "columns": 65, "num_samples": N_LIME_SAMPLES, "kernel_width": float(kw),
                     "kernel": "Gaussian exp(-d^2/(2 w^2)) on standardized columns", "sampling": "training distribution (lime default)",
                     "discretize_continuous": False, "seeds": list(LIME_SEEDS), "main_seed": 0,
                     "surrogate": "ridge regression (alpha=1)"},
            "shap": {"package": f"shap {shap.__version__}", "explainer": "TreeExplainer, interventional",
                     "background_rows": BACKGROUND_SIZE, "background_seed": BACKGROUND_SEED, "output": "minutes (raw regression output)"},
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__},
        "checks": {
            "test_rmse_reproduced": test_rmse,
            "lime_refit_max_coef_diff": float(res["lime_refit_diff"].max()),
            "shap_max_abs_reconstruction_error": float(res["shap_abs_error"].max()),
            "shap_deterministic_on_rerun": bool(shap_deterministic),
            "shap_baseline": float(shap_rows[0]["baseline"]), "mean_prediction_all_training_rows": full_train_mean,
            "lime_perturbations": perturbation,
            "raw_row_with_nan_stops_lime": True,
        },
        "weighted_vs_unweighted_r2_max_abs_difference": float((res["lime_r2_weighted"] - res["lime_r2_unweighted"]).abs().max()),
        "main_set": set_summary(main),
        "stability_main_set": {
            "top1_same_all_seeds_share": float(stab[stab["rank"] < n_main]["top1_same_all_seeds"].mean()),
            "top3_set_same_all_seeds_share": float(stab[stab["rank"] < n_main]["top3_set_same_all_seeds"].mean()),
            "top3_overlap_between_seeds_mean": float(stab[stab["rank"] < n_main]["top3_overlap_mean"].mean()),
            "top3_sign_stable_share_mean": float(stab[stab["rank"] < n_main]["top3_sign_stable_share"].mean()),
            "cv_top3_mean_of_means": float(stab[stab["rank"] < n_main]["cv_top3_mean"].mean()),
            "cv_top3_median": float(stab[stab["rank"] < n_main]["cv_top3_mean"].median()),
            "cv_top1_median": float(stab[stab["rank"] < n_main]["cv_top1"].median()),
            "r2_weighted_range_median": float(stab[stab["rank"] < n_main]["r2_weighted_range"].median()),
            "most_common_top1_feature": stab[stab["rank"] < n_main]["top1_feature_seed0"].value_counts().to_dict(),
        },
        "kernel_sensitivity_rows_not_in_evaluation_set": sens,
        "case_studies": case_out,
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=_jsonable)
    print(f"done in {time.time() - t_start:.0f}s; cases: {cases}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sensitivity", action="store_true")
    args = ap.parse_args()
    main(args.skip_sensitivity)
