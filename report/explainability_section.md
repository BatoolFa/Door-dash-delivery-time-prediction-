# Explainability section (draft for the report, Person B)

Every number below comes from `experiments/explanations/summary.json` and the CSV files next to it. The evaluation uses the **30** randomly selected test observations required by the brief (a fixed random permutation of the test rows, seed 42). The model is frozen: nothing was retrained or tuned. Section numbers refer to the professor's notes, Chapter 19 (LIME) and Chapter 20 (SHAP).

## 1. Method and where it comes from in the notes
Both methods explain the same output, the delivery time in **minutes** (the raw regression output of the saved pipeline: median imputer, then LightGBM), and both are mapped back to the 17 original features by summing the one-hot columns.

| Step | What we did | In the notes |
| --- | --- | --- |
| LIME algorithm | perturb around the row, query the black box, fit a linear model, check the local R2 | Ch19 2.13 |
| LIME sampling and weights | samples from the training distribution, Gaussian kernel weights decaying with distance, width 0.75 x sqrt(65) = 6.05, stated as the notes ask | Ch19 2.12 ("Relation to the original LIME") |
| LIME fidelity | local R2, kernel-weighted as the brief requires (with equal weights alongside, as in the worked example); below 0.7 do not trust | Ch19 2.6, 2.12, 2.14 |
| LIME stability | 5 random seeds: coefficient of variation, sign changes, rank changes | Ch19 2.17 |
| LIME limits | zone size, unrealistic samples, correlated features | Ch19 2.15 |
| Kernel-width check | compare several widths, check local R2 and repeated runs | Ch19 2.12, Try It Yourself Problem 8 |
| SHAP | TreeSHAP, interventional, 500-row background, baseline = average prediction over the background | Ch20 2.1, 2.4, 2.5 |
| SHAP check | baseline + sum of SHAP values = prediction | Ch20 2.3 (step 5), 2.4 |
| Global summary | mean absolute SHAP value | Ch20 2.4, 2.5 |
| LIME versus SHAP | slope versus contribution | Ch20 2.7 |

Settings the notes do not fix (package defaults or our choice): 5000 perturbed samples (the `lime` default), continuous features so the surrogate is linear in the feature values (LIME weights are minutes per +1 standard deviation of a column), a ridge penalty on the surrogate (the `lime` default), and a 500-row SHAP background.

Missing values: LIME stops with "Input contains NaN" on a raw row and its perturbed samples never contain NaN, so both methods explain the imputed row, which gives exactly the same prediction as the raw row.

## 2. Summary statistics over the 30 observations
| Quantity | Mean | Median | Min | Max |
| --- | --- | --- | --- | --- |
| LIME fidelity, weighted R2 | 0.599 | 0.599 | 0.593 | 0.605 |
| LIME fidelity, equal-weights R2 | 0.601 | 0.601 | 0.600 | 0.602 |
| SHAP absolute reconstruction error (minutes) | 1.0e-06 | 1.1e-06 | 2.0e-09 | 2.0e-06 |
| Top-3 feature agreement | 0.444 | 0.333 | 0.000 | 0.667 |
| Directional agreement (29 rows with a shared feature) | 0.448 | 0.500 | 0.000 | 1.000 |

* No row reaches a LIME R2 of 0.7 (0%); the surrogate's prediction at the row differs from the black box's by a median of 13.2 minutes (maximum 30.7).
* Rows sharing 0/1/2/3 features between the two top-3 lists: 1/18/11/0. Directional agreement pooled over all 40 shared features: 0.42.
* SHAP baseline 47.57 min (average prediction over all training rows: 47.53 min). The output scale is minutes for both methods.
* The 30 rows give 1 different LIME top-3 list and 17 different SHAP top-3 lists.

**Reading the results.** SHAP reconstructs every prediction and gives different top-3 lists for different rows. LIME's fidelity (about 0.60) is moderate and below the 0.7 level of Section 2.6, and it returns the same top-3 list (`orders_per_dasher`, `est_drive_minutes`, `order_protocol`) for every row. Try It Yourself Problem 8 describes this pattern for a zone that is too large: stable, low local R2, looking like a global surrogate. The weighted and equal-weights R2 differ by at most 0.01.

**Kernel-width and zone check** (10 rows that are not in the evaluation set; Section 2.12 and Problem 8):

| Setting | Kernel width | Median R2 weighted | Median R2 equal weights | Median gap to black box (min) | Top-3 overlap between 2 seeds | Top-3 agreement with SHAP |
| --- | --- | --- | --- | --- | --- | --- |
| default (global sampling) | 6.05 | 0.60 | 0.60 | 13.9 | 0.67 | 0.47 |
| global sampling | 4.0 | 0.60 | 0.60 | 10.0 | 0.73 | 0.47 |
| global sampling | 3.0 | 0.62 | 0.58 | 4.2 | 0.83 | 0.43 |
| global sampling | 2.5 | 0.60 | 0.46 | 1.1 | 0.90 | 0.40 |
| sampled around the row | 6.05 | 0.54 | 0.54 | 16.5 | 0.93 | 0.40 |
| sampled around the row | 3.0 | 0.54 | 0.53 | 16.0 | 0.97 | 0.40 |

No setting reaches 0.7. Narrowing the kernel leaves the kernel-weighted R2 at about 0.60 to 0.62 but lowers the equal-weights R2, and sampling inside a zone around the row (Section 2.13) gives about 0.54. Problem 8 says that if no radius gives both a high local R2 and stable runs, we should report that a linear local model is not adequate; we keep the package default as the main setting and report LIME as having moderate fidelity ("use with caution", Section 2.6).

## 3. Seed stability for one observation (evaluation row 20)
Grouped LIME weights (minutes per +1 SD) under five random seeds:

| Feature | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
| --- | --- | --- | --- | --- | --- |
| orders_per_dasher | +5.89 | +5.70 | +5.68 | +5.76 | +5.75 |
| est_drive_minutes | +5.41 | +5.40 | +5.42 | +5.47 | +5.48 |
| market_id | +3.26 | +4.21 | +4.23 | +4.11 | +4.05 |
| order_protocol | +4.21 | +3.79 | +3.41 | +3.78 | +3.94 |
| subtotal_usd | +2.32 | +2.52 | +2.32 | +2.46 | +2.17 |
| store_primary_category | +3.40 | +1.68 | +2.69 | +1.61 | +2.03 |

The two largest features, `orders_per_dasher` and `est_drive_minutes`, are the same under all five seeds with the same sign and a coefficient of variation of about 1%. The third place is not stable: `order_protocol` under seed 0 and `market_id` under the others (weights about 3.3 to 4.2), and `store_primary_category` varies the most (about 1.6 to 3.4). Across all 30 rows: the top-1 feature is identical under all seeds in 100% of rows, the signs of the top-3 weights never change, the median coefficient of variation of the top-3 weights is 3.0% (the notes' worked example has 15%), but the top-3 list is identical under all five seeds in none of the rows (mean overlap between two seeds 0.85), because the third and fourth features have similar weights (Section 2.17).

## 4. Case analysis (selection rules fixed before looking at the rows; figures in `report/figures/`)
* **Case 1: high LIME fidelity with strong agreement, row 20** (`fig_case_agree.png`). No row reaches R2 0.7, so "high" means the highest R2 (0.604) among the rows with the best top-3 agreement observed (2 of 3). Actual 67.0 min, model 65.3 min. `orders_per_dasher` (1.8) and `est_drive_minutes` (12.2) are above the training medians (1.2 and 9.1), so the positive LIME slopes (+5.9, +5.4 min per SD) and the positive SHAP contributions (+9.1, +5.2 min) point the same way. The third feature differs (`total_busy_dashers` for SHAP, `order_protocol` for LIME).
* **Case 2: low LIME fidelity, row 3** (`fig_case_low_fidelity.png`). R2 0.593. The R2 of all 30 rows lies between 0.593 and 0.605, so this row is only 0.006 below the median: no row is genuinely low, and the differences are too small to attribute to a property of the row. The R2 is almost the same for every row because LIME draws its samples from the whole training distribution (Section 2.12), so the fit is nearly the same linear approximation for every row. The row also shows the slope-versus-contribution point of Section 2.7: the LIME slopes for `orders_per_dasher` (+5.7) and `est_drive_minutes` (+5.4) are positive, but the row's values (1.0 and 6.0) are below the training medians, so SHAP gives them negative contributions (-2.5 and -3.7 min) and the directional agreement is 0 although both methods name the same two features.
* **Case 3: substantial disagreement, row 11** (`fig_case_disagree.png`). Top-3 agreement 0. Actual 32.9 min, model 47.5 min. This row has zero dashers on shift, zero busy dashers and zero outstanding orders, so `orders_per_dasher` is undefined and `est_drive_minutes` is missing (both imputed). SHAP's top 3 are `total_outstanding_orders` (-5.6 min; value 0 against a training median of 41), `hour` (-4.1 min) and `total_busy_dashers` (+3.9 min). LIME returns its usual three. The row is unusual, and LIME describes the model around the training distribution, so it does not reflect what is special about it (Section 2.15: LIME explains one neighbourhood and its samples ignore how columns relate).
* **Extra: missing dasher data, row 4** (`fig_case_missing_dasher.png`). All four dasher columns are missing (market 6, the market with the dasher-data gap) and were imputed. LIME still ranks the imputed `orders_per_dasher` first (+5.7 min per SD), while SHAP's largest contributions are `hour` (-1.8), `est_drive_minutes` (-1.5) and `store_primary_category` (-1.5).

## 5. Limitations
* LIME fidelity is moderate (Section 2.6), and LIME gives one top-3 list for all explained rows (Section 2.12, Problem 8). Its perturbed samples are unrealistic: 41% contain a negative count and 99.98% of one-hot entries are not 0 or 1 (Ch19 2.15).
* SHAP depends on the background data and can split credit between correlated dasher columns (Ch20 2.6). For rows with missing dasher values both methods explain the imputed value.
* Neither method gives causal effects (Ch19 2.16, Ch20 2.6), and the model explains only about 37% of the variance.
* Data caveats from the model stage apply: four weeks of 2015, dasher data mostly missing in market 6, busy dashers above on-shift dashers in about 20% of rows.

## 6. Draft plain-language text for the app (for Person C; the brief asks for this)
> The model estimates this delivery will take about **[prediction] minutes**. On orders like this it is typically off by about 10 minutes, because it does not know about traffic, weather or how busy the restaurant is. A typical order in the data takes about 48 minutes. The **SHAP** chart shows how much each detail of this order pushed the estimate above or below that typical value. The **LIME** chart shows how the estimate would change if a detail changed a little around this order. The two methods ask slightly different questions, so they do not always agree. LIME's simple local model only matches the real model moderately well (the fit score shown is about 0.6), so treat LIME as a rough guide. These charts show what the model relies on, not what actually causes a delay.
