# Delivery Time Prediction with Explainable ML

Predicts DoorDash delivery time (in minutes) from order, dasher-supply and time features, and explains each prediction with LIME and SHAP in a Streamlit app.

Course project: Introduction to Machine Learning, Project 2 (MLOps and Explainable ML).

**Live app:** https://doordashdeliverytimeprediction.streamlit.app/

## Team

| Member | Role |
| --- | --- |
| Huzaifa Iqbal | Data, preprocessing and models |
| Daniyaal Bokhari | LIME and SHAP explanations |
| Syeda Fatima Batool | Streamlit app and deployment |

## Data

- **Source:** [DoorDash ETA Prediction](https://www.kaggle.com/datasets/dharun4772/doordash-eta-prediction/data) on Kaggle (`historical_data.csv`), downloaded in December 2026.
- **Size:** about 197,000 orders from 21 January to 18 February 2015.
- **Target:** delivery time in minutes (delivery timestamp minus order creation timestamp).
- **Features:** 17 inputs (14 numeric, 3 categorical): item counts and prices, dasher and order load, estimated order-place and drive times, hour and day of week (US Pacific time), market, order protocol and store category.
- The CSV is expected at `data/historical_data.csv`. It is not committed to the repository (`data/` is ignored), so download it from the Kaggle page above.

## Results

10-fold cross-validation on 157,823 training rows (errors in minutes):

| Model | Role | CV RMSE | CV MAE | CV R2 |
| --- | --- | --- | --- | --- |
| Ridge | Interpretable baseline | 15.46 | 11.31 | 0.267 |
| Random Forest | Black box | 14.80 | 10.83 | 0.328 |
| LightGBM | Black box (final model) | 14.30 | 10.42 | 0.373 |

The final LightGBM model scored RMSE 14.27, MAE 10.37 and R2 0.370 on the held-out test set of 39,460 rows, which was evaluated once. Always predicting the mean gives an RMSE of 17.98.

## Repository layout

```
app.py                 Streamlit app (loads saved files, never retrains)
src/
  preprocessing.py     cleaning, feature building, category encoding
  data.py              prepare_data(): the fixed train/test split
  run_experiments.py   cross-validated comparison of the models
  finalize.py          fits the chosen model on all training rows and saves it
  evaluate_test.py     scores the saved model on the test set, once
  explain.py           LIME and SHAP helpers (one row at a time, also usable by the app)
  run_explanations.py  evaluates LIME and SHAP on 30 random test rows, writes tables and figures
  make_explainer_artifacts.py  saves the small files the app's explanations need
  make_context_stats.py  saves training averages used in the app's explanation text
artifacts/             saved model, category spec, input schema, explainer and context files
experiments/           cross-validation log, best settings, test result
notebooks/             EDA, models, explanations
report/                the final report (LaTeX source in main.tex and part*.tex, compiled report.pdf) and its figures
```

## Setup

Python 3.11 or newer is required (the pinned packages do not install on older versions). The project was developed and tested with Python 3.12.

```bash
git clone https://github.com/huzaifai005/Door-dash-delivery-time-prediction-
cd Door-dash-delivery-time-prediction-
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put `historical_data.csv` in the `data/` folder.

## Reproduce the results

Run from the repository root.

```bash
python -m src.run_experiments ridge
python -m src.run_experiments rf
python -m src.run_experiments lgbm
python -m src.finalize lgbm
python -m src.evaluate_test
python -m src.make_explainer_artifacts
python -m src.make_context_stats
python -m src.run_explanations
```

`run_experiments` writes `experiments/cv_results.csv` and `experiments/best_<model>.json`. `finalize` writes the files in `artifacts/`. `evaluate_test` refuses to run twice so the test set is not reused for tuning. `make_explainer_artifacts` writes `artifacts/explainer_artifacts.joblib` (LIME's training mean and standard deviation, and a 500-row SHAP background sample). `make_context_stats` writes `artifacts/context_stats.json` (average delivery time by hour and by day, and the median of each numeric input, from the training rows only), which the app uses to put an order in context. `run_explanations` only explains rows with the frozen model (about a minute) and writes `experiments/explanations/` and `report/figures/`.

## Explainability interface

The app imports these from `src/explain.py`. `row` is a one-row DataFrame of the 17 original features (what the app's `build_row()` returns). Nothing is trained or re-fitted: they load `artifacts/final_model.joblib`, `artifacts/category_spec.json` and `artifacts/explainer_artifacts.joblib`, and take about half a second per row. Both methods explain the same output, the delivery time in **minutes** (the raw regression output), and both are mapped back to the 17 original features (one-hot columns summed).

| Function | Returns |
| --- | --- |
| `explain_lime(row, seed=0)` | `weights` (17 features, minutes per +1 SD), `r2_weighted` (local fidelity), `r2_unweighted`, `local_pred` (surrogate prediction), `bb_pred` (black-box prediction), `top3` |
| `explain_shap(row)` | `values` (17 features, minutes), `baseline` (expected value), `reconstructed`, `abs_error`, `black_box_pred`, `scale`, `top3` |
| `explain_both(row, seed=0)` | `prediction`, `lime`, `shap`, `top3_agreement`, `shared_top3`, `directional_agreement` (NaN if no shared feature), `imputed_inputs` (inputs that were missing and replaced by the model's median imputer) |
| `plain_language_summary(result, typical_error_minutes=None)` | a short generic text built from `explain_both`'s result (kept for the notebooks; the app builds its own, more detailed text from the SHAP values and `context_stats.json`) |

Example: `res = explain_both(row)`, then plot `res["lime"]["weights"]` and `res["shap"]["values"]` as bar charts and show `res["lime"]["r2_weighted"]`, `res["lime"]["local_pred"]`, `res["lime"]["bb_pred"]`, `res["shap"]["baseline"]`, `res["shap"]["reconstructed"]` and `res["shap"]["abs_error"]`.

## Run the app

```bash
streamlit run app.py
```

The app loads the saved model from `artifacts/` and never retrains. It is deployed on Streamlit Community Cloud from the `main` branch (main file `app.py`); each push to `main` rebuilds it.

## Limitations

- The data covers only about four weeks in early 2015, so results may not hold for other periods.
- Dasher columns are mostly missing in one market, and busy dashers exceed onshift dashers in about 20% of rows, which contradicts the data dictionary.
- There is no traffic, weather or restaurant-load information, so the model explains about 37% of the variance and is typically off by about 10 minutes.

## AI tools declaration

Claude (Anthropic) was used for planning the project structure and for writing and debugging code. All modelling choices were checked against the DataCamp End-to-End Machine Learning course, and the team is responsible for the results and the report.
