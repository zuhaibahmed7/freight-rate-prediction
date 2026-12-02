# Freight Rate Prediction

Predict the posted rate (US$) of 12,000 future freight loads (Nov–Dec 2025) from 48,000 labelled loads
(Jan–Oct 2025), validated with out-of-time backtests.

**Result (61-day forecast backtests, clean-label rows):** MAPE 2.43 %, median APE 2.05 %, MAE $58.
Unseen-city hold-out MAPE 2.08 %. The full write-up is in `report/Freight_Rate_Report.pdf`.

## Approach in one paragraph

1. **Clean** – fix negative / missing `weight`; detect and drop the 677 (1.4 %) training rows whose label is
   ~0.2–0.45× or ~2.2–4.7× the expected rate (a clean gap separates them from normal noise).
2. **Features** – log-distance, equipment, weight, plus geography (lat/lon of both ends, haversine, bearing).
   `market_index`, `quote_signal` and calendar features were tested and *rejected* because they hurt out-of-time accuracy.
3. **Model** – 50/50 blend (in log space) of LightGBM and a smooth degree-3 ridge model on `log(posted_rate)`.
   The ridge component extrapolates safely to cities never seen in training (8 appear in validation.csv).
4. **Recent-level correction** – add the mean residual of the last 14 training days, decayed with
   `exp(-days_ahead / 30)`, to track the slowly drifting market-wide price level.
5. **Validation** – expanding-window *time* backtests (train on the past, predict the next 61 days), plus an
   unseen-city hold-out. Never a random split (the data is a time series and validation.csv is the future).

## Repository layout

```
├── data/                      # put the 4 provided CSVs here (git-ignored, see below)
├── src/
│   ├── config.py              # paths and constants
│   ├── cleaning.py            # feature repair + corrupted-label detection
│   ├── features.py            # feature engineering and feature sets for ablations
│   ├── models.py              # LightGBM, GeoRidge, blend
│   ├── pipeline.py            # fit() / predict() incl. recent-level correction
│   ├── validate.py            # time backtests, ablations, city hold-out  -> outputs/*.csv
│   ├── make_figures.py        # report figures                            -> report/figures/
│   └── make_submission.py     # final fit on all data + submission files
├── outputs/                   # validation / ablation results (CSV)
├── report/                    # Freight_Rate_Report.pdf/.docx + build script + figures
├── scorer_results/            # candidate_december.png (created by score.py)
├── validation_predictions.csv # SUBMISSION FILE (load_id,predicted_rate; 12,000 rows)
├── score.py                   # provided scorer
├── run_all.sh
└── requirements.txt
```

## How to run

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Copy the provided files into `data/` with these exact names:
`train_test.csv`, `validation.csv`, `december_chart_inputs.csv`, `validation_predictions_template.csv`.

**Just generate the submission (≈ 20 seconds):**

```bash
python -m src.make_submission
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs_predicted.csv
```

This writes `validation_predictions.csv` and `data/december_chart_inputs_predicted.csv`, and the scorer
creates `scorer_results/candidate_december.png`.

**Reproduce every number and figure in the report (≈ 5 minutes):** `./run_all.sh`
(or `python -m src.validate && python -m src.make_figures`).

**Rebuild the report (optional, needs Node + the `docx` package):** `node report/build_report.js`

## Key findings

* Rate ≈ linear in distance (corr 0.91); rate/mile falls with distance; Reefer +13 %, Flatbed +8 % per mile vs Dry Van.
* Weight has a small monotone effect (about −4 % for light loads to +3 % for heavy ones).
* Geography matters beyond distance: city effects track latitude (r ≈ −0.83) and are stable over time.
* A market-wide price level drifts ±6 % over the year and is persistent for weeks but not months.
* ~1.4 % of training labels are corrupted; dropping them lowers MAE by ~7 %.

## Data-quality issues and handling

| Issue | Handling |
|---|---|
| 677 corrupted labels (≈0.2–0.45× or ≈2.2–4.7× expected) | detected with a robust log-log baseline, dropped from training, excluded from "clean" metrics |
| Negative weight (292 train / 145 val) | sign flip → `abs()` + flag |
| Missing weight (300 / 165) | median imputation + flag |
| Missing `market_index` (374 / 249) | feature not used in final model |
| 8 cities only in validation.csv (12 % of rows) | geography as smooth lat/lon, never city IDs; hold-out tested |

## Notes and limitations

* The December chart is almost flat by design (≈ $828): there is no December history and calendar/market
  features degraded out-of-time accuracy. The only date effect is the fading recent-level correction.
* `market_index` / `quote_signal` are intentionally unused; `december_chart_inputs.csv` does not contain them either.
* The assessment data is not committed (employer-provided); copy it into `data/` to run.
