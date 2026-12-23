# Freight Rate Prediction & Self-Updating ML Platform

End-to-end freight load rate (`posted_rate`) forecasting pipeline and full-stack web application (**FastAPI + React + SQLite + Docker**) built on `train_test.csv` (48,000 Jan–Oct 2025 loads), `validation.csv` (12,000 Nov–Dec 2025 loads), and `december_chart_inputs.csv`.

---

## What Is What (Project Structure & File Guide)

| Path | What It Is & What It Does |
|---|---|
| `data/train_test.csv` | Baseline labeled training dataset (48,000 loads, `2025-01-01` to `2025-10-31`). |
| `data/validation.csv` | Unlabeled validation loads (12,000 loads, `2025-11-01` to `2025-12-31`, includes 8 unseen cities). |
| `data/validation_predictions_template.csv` | Submission ID template (`TE-000001` through `TE-012000`). |
| `data/december_chart_inputs.csv` | Fixed 31-day December 2025 lane benchmark (`Lexington -> Fort Wayne`, 360 mi, Dry Van, 32,000 lb). |
| `src/features.py` | Data cleaning (`quote_signal` removal, `abs(weight)`, `daily_mi` imputation) and extrapolation-safe geospatial/temporal features (`X_tree`, `X_time`). |
| `src/validate.py` | Runs 3-fold expanding-window temporal CV + 8-city unseen-city spatial validation and generates EDA/CV charts in `reports/`. |
| `src/model_service.py` | Core training/inference engine supporting `eco` (<512 MiB LightGBM), `fast` (LGB+CAT+XGB), and `full` (8-model ensemble) modes. |
| `src/continuous_learning.py` | Post-mortem drift audit, sliding-window merge/trim (`merge_and_slice_window`), Champion-vs-Challenger gating, and rollback logic. |
| `src/train_and_predict.py` | Initial full-dataset training CLI that outputs `models/ensemble_bundle.joblib`, `validation_predictions.csv`, and `data/december_chart_inputs.csv`. |
| `src/retrain.py` | **CLI command for retraining when new labeled actuals arrive** (audits new data, trims rolling month window, retrains, logs to SQLite, saves updated bundle). |
| `src/generate_report.py` | Generates `reports/Freight_Rate_ML_Report.pdf` and `.docx` with validation metrics and charts. |
| `backend/main.py` | FastAPI REST API + static React SPA server (`http://127.0.0.1:8000`). |
| `backend/db.py` | SQLite persistence (`app_data/freight.db`) for quote history, training runs, drift audits, expert diagnoses, and attached documents. |
| `frontend/` | React 18 + Vite + Recharts UI (`Rate Estimator`, `Continuous Learning`, `Model Training Lab`, `EDA & Validation`, `Batch & Scorer`). |
| `models/ensemble_bundle.joblib` | Active deployed model bundle (contains fitted Ridge + GBDT/MLP models, 72 city coordinates, `daily_mi`, and imputation medians). |
| `models/ensemble_bundle.prev.joblib` | Previous Champion backup used for 1-click rollback. |
| `app_data/` | Local runtime storage (`master_labeled_data.csv`, `freight.db`, `expert_docs/`). *(Ignored by Git.)* |
| `score.py` | Official assessment validator producing `scorer_results/candidate_december.png`. |
| `Dockerfile` & `render.yaml` | 2-stage Docker build + Render Blueprint for cloud deployment. |

---

## How to Retrain When You Have New Data

Whenever you receive new labeled actuals (e.g., `nov_dec_actuals.csv` or `new_year_train.csv` containing `posted_rate` and load columns `pickup, delivery, equipment, weight, date`), you can retrain either via **CLI (recommended for `Full` 8-model training & permanent Git deploy)** or via the **Web UI**.

### Option A: Retrain Locally via CLI (Recommended)

1. **Activate your environment**:
   ```powershell
   cd "C:\Users\Mohit Paladugu\Downloads\freight-rate-ml"
   .venv\Scripts\activate
   ```

2. **Run the sliding-window retrain command**:
   ```powershell
   python src/retrain.py `
     --actuals data\train.csv `
     --eval-test data\test.csv `
     --window-months 10 `
     --mode full `
     --expert-name "Mohit" `
     --reasons "Seasonal Capacity Crunch" "Fuel Surcharge Shift" `
     --notes "Added 2026-01..2026-05 actuals and evaluated on 2026-06 test.csv."
   ```
   **What each flag means**:
   - --actuals: Path to your new labeled CSV (posted_rate required; e.g., data\train.csv).
   - --eval-test: *(Optional)* Path to a future labeled holdout CSV (e.g., data\test.csv) to score immediately after retraining.
   - `--window-months`: How many recent months to keep after merging old + new data (e.g., `10` drops the oldest 2 months when 2 new months arrive; `12` keeps 1 full year; `0` keeps all history).
   - `--mode`:
     - `full`: Trains 2 seeds × (`LightGBM + CatBoost + XGBoost + MLP`) — highest accuracy (~4.5 min).
     - `fast`: Trains 1 seed × (`LightGBM + CatBoost + XGBoost`) (~2 min).
     - `eco`: Single-threaded `float32` `LightGBM + Ridge` (~22s, fits inside 512 MiB RAM).
   - `--reasons` / `--notes`: Saves your domain explanation into SQLite (`app_data/freight.db`) and `reports/retrain_summary_<run_id>.json`.

3. **(Optional) Refresh validation predictions with the newly retrained bundle & run `score.py`**:
   ```powershell
   python src/train_and_predict.py --predict-only
   python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
   ```

4. **Push updated model bundle to GitHub (auto-updates Render)**:
   ```powershell
   git add models/ensemble_bundle.joblib models/ensemble_bundle.prev.joblib reports/
   git commit -m "Retrain model bundle on new rolling window data"
   git push origin master
   ```


### Rolling Window & Multi-Year Rules (No Hard Limit)
- There is **no 10-month or 1-year limit**: `--window-months` in `src/retrain.py` accepts any number (`0` = **All History** across multiple years). The Web UI supports `6 / 10 / 12 / 18 / All History (0)` plus **Custom Exact Months (`1–60`)**.
- **Regime-shift tip**: When a new year resets pricing levels (e.g., `2026` vs `2025`), compare `--window-months 5` (recent year only) vs `10` vs `0` using `--eval-test data\test.csv` to pick the lowest RMSE.
- **Render Free (`512 MiB` RAM) limit**: Locally you can train on years of data in `Full` mode; on Render Free use `Eco` mode with ~6–12 months (~30k–55k rows, tested at `347.2 MiB` peak).
### Option B: Retrain Directly in the Web UI (`Continuous Learning` Tab)
1. Open the **Continuous Learning** tab (`http://127.0.0.1:8000` locally or your Render URL).
2. **Step 1**: Upload your new labeled CSV (must include `posted_rate`) → click **Upload Actuals & Audit Errors** to inspect RMSE, MAE, Bias, and diagnostics before retraining.
3. **Step 2**: Choose preset or custom **Other** reasons, attach supporting documents (`.pdf`, `.docx`, `.csv`, `.txt`), and set your **Rolling Window** (`6 / 10 / 12 / 18 / Custom N / All`).
4. **Step 3**: Choose **`Eco`** (if running on Render Free 512 MiB) or **`Full`** (if running locally), click **Merge Window, Retrain & Evaluate**, and click **Export Model Bundle** to back up the `.joblib` if running on an ephemeral cloud disk.

---

## Initial Setup, Validation & App Launch

### 1. First-Time Environment Setup & Baseline Training
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt

python src/validate.py
python src/train_and_predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python src/generate_report.py
```

### 2. Launch Full-Stack Web App Locally
```powershell
# Build React frontend (pre-built in frontend/dist)
cd frontend && npm install && npm run build && cd ..

# Start FastAPI + React UI at http://127.0.0.1:8000
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 3. Run via Docker
```powershell
docker build -t freight-rate-ml .
docker run -p 8000:8000 freight-rate-ml
```

---

## Key Data-Quality Findings & Validation Benchmarks

1. **`quote_signal` Leakage Trap**: Correlates at $r = +0.996$ in Jan/Feb/Mar/Jun/Sep and $r = -0.993$ in Apr/May/Jul/Oct, then becomes pure noise ($r \approx 0.00$, $2.05 \pm 0.22$) in August and across `validation.csv` (Nov–Dec), and is absent from `december_chart_inputs.csv`. Dropped completely.
2. **Negative `weight` Sign-Flips**: 292 train and 145 validation rows had negative weights (`-47,500` to `-5,000` lb) scaling with `abs(weight)`; repaired via `abs(weight)` + missingness flag + median imputation (`31,496` lb).
3. **Missing `market_index` & Outliers**: Imputed via same-day `daily_mi`; 677 (`1.41%`) uncorrelated target outliers (`<0.65x` or `>1.65x` equipment-distance median) filtered from training.
4. **8 Unseen Cities in Validation**: Modeled via continuous coordinates, Haversine distance, circuity, and bearing instead of city-name IDs.

| Model | Fold 1 (Jul–Aug) Clean RMSE | Fold 2 (Aug–Sep) Clean RMSE | Fold 3 (Sep–Oct) Clean RMSE | Fold 3 Clean MAE | Fold 3 Clean R² | Unseen-City Clean RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Baseline LGBM (Raw, No Time Decomp.) | $149.22 | $161.29 | $163.49 | $113.15 | 0.98587 | N/A |
| Hybrid Ridge + MLP | $71.44 | $49.58 | $50.43 | $34.97 | 0.99866 | $54.62 |
| Hybrid Ridge + XGBoost | $89.53 | $45.33 | $45.69 | $31.65 | 0.99890 | $55.26 |
| Hybrid Ridge + LightGBM | $94.81 | $45.26 | $45.22 | $31.22 | 0.99892 | $55.33 |
| Hybrid Ridge + CatBoost | $85.96 | $44.21 | $45.44 | $31.50 | 0.99891 | $53.58 |
| **Hybrid Ensemble (35/35/20/10)** | **$87.72** | **$44.41** | **$45.14** | **$31.24** | **0.99892** | **$53.63** |

---

## Production Limits & 10-Point System Audit (Current Deployment)

Measured on the current codebase (`backend/main.py`, `backend/db.py`, `src/model_service.py`, `Dockerfile`, `render.yaml`) deployed on **Render Free (`512 MiB` RAM, `0.1 vCPU`, single container, ephemeral disk)**:

| # | Area | Current Measured / Architectural Limit | Current Bottleneck / Gap |
|---|---|---|---|
| 1 | **How Features Work** | 1-row `/api/predict` measured at `243.5 ms` locally (`12,000`-row batch `0.31 s`); `eco` retrain `22.26 s` (`347.2 MiB` peak); `full` retrain `279.91 s` (local only). | Rebuilds `pd.DataFrame` + `daily_mi` `pd.Series` on every single-row request; `fast`/`full` training exceeds `512 MiB` RAM on Render Free. |
| 2 | **Where Data Is Stored** | SQLite `app_data/freight.db` + CSVs (`train_test.csv` `5.69 MB`, `train.csv` `2.90 MB`, `validation.csv` `1.33 MB`) + `ensemble_bundle.joblib` (`6.7 MB`). | Render Free filesystem is **ephemeral** (runtime uploads, SQLite rows, and retrained bundles reset on 15-min idle sleep or redeploy unless exported/pushed to Git). |
| 3 | **1,000 Users at Once** | Comfortably supports **~5–15 concurrent active users** on Render Free (`~1–3` single quotes/sec on `0.1 vCPU`); 1,000 simultaneous users will queue/time out. | Single Uvicorn worker, no prediction/chart response cache (every initial page load re-runs the 31-day December trajectory), and blocking `score.py` subprocess. |
| 4 | **Security Holes** | Open demo posture (0 auth gates, unlimited upload size). | No auth/API key on `/api/train`, `/api/cl/*`, or `DELETE`; `CORS allow_origins=["*"]`; `await file.read()` has no byte cap (OOM risk); no rate limiting or strict `audit_id` regex check. |
| 5 | **Server Crash → Recovery** | Committed `ensemble_bundle.joblib` (`6.7 MB`) + `ensemble_bundle.prev.joblib` auto-reload on boot; if missing, auto-trains `eco`. | `_STATE["jobs"]` is in-memory only (active job status lost on crash); `master_labeled_data.csv` overwrites directly without atomic temp-file swap. |
| 6 | **Scalable Database Design** | Single-file SQLite (`3` tables: `training_runs`, `prediction_history`, `drift_audits`), fine up to ~100k local rows. | Opens fresh `sqlite3.connect` per call without `WAL` mode, `busy_timeout`, or secondary indexes; cannot share writes across multiple web replicas. |
| 7 | **Authentication + Security** | Publicly accessible endpoints; safe filename stripping (`Path(name).name`) on expert doc downloads. | Lacks Admin/Operator token auth, security headers (`X-Content-Type-Options`, `X-Frame-Options`), upload extension/size enforcement, and request throttling. |
| 8 | **APIs + Backend Architecture** | Clean REST API (`FastAPI` + Pydantic), non-blocking `async def` training status polling (`2–28 ms`), single-job training lock (`409`). | In-process `threading.Thread` training shares CPU/RAM with web serving; `/api/predict/score-validation` lacks a single-flight lock; `607.7 KB` JS bundle served uncompressed without GZip. |
| 9 | **Deployment + Cloud Infra** | **Render Free**: `213.1 MiB` idle RAM, `347.2 MiB` peak `eco` retrain RAM (`<512 MiB` cap), `~50 s` cold start after 15-min idle sleep. | Hard `512 MiB` RAM ceiling, `0.1 vCPU` CPU throttling, no persistent disk, no external Redis/Postgres worker tier. |
| 10 | **Scalability + System Design** | Single-node modular monolith suited for single-user/small-team demos (`<= ~55k` rows for in-cloud `eco` retraining). | Inference, training, batch scoring, and static UI share one process; horizontal scaling requires external DB/object storage + separate worker queue. |