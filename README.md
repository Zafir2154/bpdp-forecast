# BPDB Electricity Demand & Load-Shedding Forecasting

Reproducible ML pipeline and Flask app that forecasts, for each day:

* **Task A** - evening-peak demand, `Max. Demand at eve. peak (Generation end)` (MW)
* **Task B** - national load shedding (MW) = sum of the nine `<Zone>_load` columns, reported as a risk tier

```
data/                      Bangladesh_Electricity_Dataset_2019_2026.csv
artifacts/                 load_forecast_model.joblib, feature_columns.json, metrics.json, comparison tables, plots
notebooks/                 01_eda.ipynb, 02_modeling.ipynb
src/features.py            cleaning, causal imputation, features, leakage test, serving-row builder
src/train.py               chronological split, TimeSeriesSplit tuning, model comparison, diagnostics, artifacts
app.py, templates/, static/  Flask + Tailwind forecaster
```

## Quick start

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python -m src.train          # ~2 min on 1 CPU with defaults; raise --n-iter for a wider search
python app.py                # http://127.0.0.1:5000
```

Retrain on your machine rather than trusting the shipped `.joblib`: it is tied to the scikit-learn version that produced it (the app prints a warning on mismatch).
Useful flags: `--n-iter 20 --n-splits 5`, `--final-fit trainval` (do not refit on the test months).

## What the data actually contains

Checked before building anything; the pipeline handles each point explicitly.

| Finding | Handling |
|---|---|
| Data starts **2019-11-21**, not Jan 2019 (only 41 rows in 2019) | Train "2019-2024" = 2019-11-21 to 2024-12-31 |
| **20 missing dates** (e.g. 2024-07-18 to 07-23), no duplicates | Re-inserted to give a continuous daily index; their targets are not scored |
| `Minimum Generation Forecast up to 8:00 hrs.` is **blank for all of 2025-26** | Falls back to yesterday's actual minimum generation (corr 0.91 with the forecast) and sets `min_gen_fcst_available=0` |
| Dhaka max temp = 0.0 on 2026-04-05 and 2026-05-05 | Masked, then causally imputed |
| 21 days with no target (incl. 2026-05-13) | Features use causal imputation; these days are excluded from fitting and metrics |
| Load shedding is ~0 before 2022, then occurs on 50-65% of days | Risk tiers are most meaningful for 2022+ |

## Leakage controls

* Same-day `Evening-peak Generation`, `Highest/Minimum/Day-peak Generation`, sub-station demand and all zone columns are never features (`LEAKY_COLUMNS`).
* Every history feature is `.shift(k>=1)`; imputation uses only earlier values.
* `verify_no_leakage()` corrupts every same-day column at random dates and asserts the features for that date do not move. It runs on every training run and in the notebook.
* Train/serve parity: `train.py` asserts the Flask feature builder reproduces a training row exactly.
* Splits are chronological with `shuffle=False`: train 2019-2024, validation 2025, test 2026-01-01 to 2026-08-03. Hyper-parameters are tuned with `TimeSeriesSplit` on the training years only; validation picks the winner; models are re-fit on train+val before the test months are scored.
* The demand model predicts `demand - demand_lag_7d`, and level features are expressed as ratios to `lag_7d`, so tree models are not asked to extrapolate beyond the 2019-24 demand range.

## Results (run with `--n-iter 6 --n-splits 4`, sklearn models only)

XGBoost, LightGBM and SHAP were not installed where this was run, so the table covers Linear/Ridge/Random Forest/Gradient Boosting. They are picked up automatically when installed, so expect your numbers to differ slightly.

**Task A - evening-peak demand (MW)**

| Model | Val RMSE | Val MAPE | Test MAE | Test RMSE | Test MAPE |
|---|---|---|---|---|---|
| Naive (same weekday last week) | 1327 | 6.8% | 1477 | 2116 | 11.2% |
| Linear Regression (baseline) | 880 | 5.1% | 686 | 962 | 5.2% |
| Ridge (baseline) | 874 | 5.1% | 699 | 974 | 5.3% |
| **Random Forest (deployed; best on val)** | **809** | **4.3%** | 706 | 1028 | 5.4% |
| Gradient Boosting | 879 | 4.8% | 702 | 975 | 5.2% |

The ensemble beats the best baseline by **7.4% RMSE on validation** but is **statistically indistinguishable on the 2026 test months** (Gradient Boosting -1.3% vs Linear Regression). Demand is strongly autoregressive, so a regularised linear model captures most of the signal; do not expect large ensemble gains on this series.

**Heatwave diagnostics (test, April-August days above 34 C, n=36)**: Random Forest MAE 684 MW / MAPE 4.6%, but **bias -280 MW (under-forecasting)**; Gradient Boosting under-forecasts by about -430 MW. Heatwave days are not worse in relative error than cooler summer days, but the model systematically lags the demand surge.

**Task B - national load shedding (MW)**

| Model | Val MAE | Val RMSE | Test MAE | Test RMSE |
|---|---|---|---|---|
| Persistence (yesterday) | 60.7 | 154.6 | 223.3 | 447.8 |
| Ridge | 124.6 | 171.2 | 229.0 | 415.8 |
| **Gradient Boosting (deployed)** | 80.5 | **142.8** | 235.3 | 423.4 |

Shedding is hard to forecast: ensembles improve RMSE over persistence (about 5% on test, 8% on val) but **not MAE**, and tier accuracy on test is 63.6% vs 66.8% for persistence (High/Severe recall is equal at 69%). Treat the tier as a risk signal, not a precise dispatch number.

**Regional disparity (Apr-Aug 2026)**: Mymensingh receives **28.6% of national shedding on 8.3% of demand** (disparity index 3.5; shedding = 14.9% of its demand). Dhaka's index is 0.44 (16% of shedding on 36% of demand). Full table: `artifacts/regional_disparity.csv`.

**Top predictors**: demand relative to yesterday, 7-day mean demand, the minimum-generation signal, last-week demand, temperature (`artifacts/feature_importance_*.csv/png`; SHAP plots are added when `shap` is installed).

## Flask app

`app.py` loads the model bundle and `feature_columns.json` once at import. `POST /predict` (JSON or form) validates every field server-side (types, ranges, holiday category 0-3, date 2019-11-21 to 2035-12-31) and returns `422` with per-field errors.

```bash
curl -s localhost:5000/predict -H 'Content-Type: application/json' -d '{
  "date":"2026-08-10","holiday_cat":0,"temp_max_c":37.8,"min_gen_forecast_mw":13400,
  "gas_limit_mw":4300,"coal_limit_mw":0,"hydro_limit_mw":0,"shutdown_mw":2200,
  "demand_lag_1d":17200,"demand_lag_7d":16900,"demand_lag_14d":16700,"shed_lag_1d":300}'
```

The page has three presets (normal day, heatwave, fuel constraints). Optional inputs left blank (rolling statistics, 30-day peak generation, forecast) are estimated from the lags and listed in the response under `approximated_inputs`. Supplying them gives a more faithful forecast.

## Caveats

* The four supply constraints and temperature are same-day values in the dataset. The app treats them as day-ahead inputs (declared outages, weather forecast), as requested.
* "Max demand (generation end)" includes demand that was not served (it is above actual generation on shedding days), which is why it is noisy at 17-18 GW.
* The deployed model is re-fit on **all** labelled days through 2026-08-03 (`--final-fit all`), so it has seen the test months; reported metrics come from the train+val refit.
* The UI loads Tailwind and the font from CDNs; it needs internet access on first load.
* Notebooks are saved without outputs. Every code cell was executed once against these artifacts to confirm it runs.
