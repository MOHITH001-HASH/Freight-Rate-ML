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

## Production Limits & 10-Point System Audit (Render Free `512 MiB` Optimization)

Measured after applying DSA, memory-layout, database, security, and caching optimizations across `src/features.py`, `src/model_service.py`, `src/continuous_learning.py`, `backend/db.py`, `backend/main.py`, and `frontend/vite.config.js` on **Render Free (`512 MiB` RAM, `0.1 vCPU`, single container, ephemeral disk)**:

| # | Area | Optimized Capability & Measured Limit | Engineering & DSA Optimization Applied |
|---|---|---|---|
| 1 | **How Features Work** | Fast-path 1-row prediction **`13.0–16.3 ms`** Python (`12.84 ms` HTTP LRU hit vs `243.5 ms` cold / `46.79 ms` warm DataFrame before); `12,000`-row batch **`0.500 s`** (`0.0` dollar parity diff across 120 test rows); `eco` retrain **`13.02–17.34 s`** at **`317.8 MiB`** peak RSS. | $O(U + N)$ `pd.factorize` + `PeriodIndex` unique-date offsets (`src/features.py`), pure-NumPy `predict_fast_rows`, precomputed 7-slot `dow_fallback` array, `float32` feature matrices, and column-pruned EDA (`src/model_service.py`). |
| 2 | **Where Data Is Stored** | SQLite `app_data/freight.db` (`WAL` mode) + rolling CSVs (`train_test.csv` `5.69 MB`, `validation.csv` `1.33 MB`) + `ensemble_bundle.joblib` (`6.7 MB`), cached at **`0.34 ms`** vs **`102.6 ms`** cold read (~303x faster). | `(st_mtime_ns, st_size)` $O(1)$ cache on `get_master_summary()`, atomic temp-file `os.replace` writes for master CSV and joblib bundles (`_atomic_joblib_dump`). *(Render Free disk remains ephemeral across idle sleep/redeploy.)* |
| 3 | **1,000 Users at Once** | Repeated identical single quotes & 31-day charts served in **`12.84 ms`** and **`2.27 ms`** (`35.69 ms` cold); uncached/cached `/api/eda/summary` compressed to **`6,395 B`** via GZip; single-flight scorer lock (`409`). | Bounded `OrderedDict` LRU caches (`2,048` single quotes, `512` lane forecasts), GZip wire compression, and `score_lock`. *(Sustained uncached spikes beyond ~25–40 concurrent users remain CPU-bound by Render Free `0.1 vCPU`.)* |
| 4 | **Security Holes** | Zero-trust input guards: `413` over `25 MB` CSV / `10 MB` doc, `400` on disallowed extensions or invalid `audit_id` (`^aud_[a-f0-9]{8}$`), path-traversal containment, `deque` sliding-window rate limits (`429`), strict CORS allowlist. | Streaming chunked upload reader (`_read_upload_capped`), $O(1)$ amortized per-IP `deque` rate limiter, canonical path `.resolve()` checks, security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`). |
| 5 | **Server Crash → Recovery** | Stale `queued`/`running` jobs automatically recovered to **`interrupted`** on restart (`training_jobs` table tested via Uvicorn reboot); zero partial-write corruption on CSVs or `.joblib` models. | Persistent SQLite `training_jobs` state synced every ≥10% progress + startup `mark_stale_jobs_interrupted()` + atomic `os.replace` swaps on bundles and rolling CSVs. |
| 6 | **Scalable Database Design** | Concurrent reads + non-blocking writes across 4 indexed tables (`training_runs`, `prediction_history`, `drift_audits`, `training_jobs`), fast `ORDER BY` queries without table scans up to local disk limits. | SQLite `PRAGMA journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000`, `temp_store=MEMORY`, plus descending `created_at`/`trained_at`/`status` indexes (`backend/db.py`). |
| 7 | **Authentication + Security** | Optional zero-config Operator Auth via `ADMIN_API_KEY` env var (`401` when enabled & missing/invalid), constant-time `hmac.compare_digest`, React UI auto-prompts & attaches `X-API-Key` for `/api/train`, `/api/cl/*` mutations, `DELETE`, and scorer runs. | FastAPI `Depends(_require_admin_auth)` dependency injection + frontend `window.fetch` interceptor in `frontend/src/App.jsx` (stays zero-friction when `ADMIN_API_KEY` is unset). |
| 8 | **APIs + Backend Architecture** | Modular FastAPI REST backend with $O(1)$ LRU quote/range endpoints (`12.8 ms` / `2.3 ms`), $O(L \log 6)$ `heapq.nlargest` drift audit, single-flight scorer lock (`409`), GZip responses, and split React chunks (`49.4 KB` app chunk). | Eliminated per-request DataFrame/pandas overhead on interactive endpoints (`predict_fast_rows`), replaced full sort with min-heap top-6 selection, split `index.js` (`607.7 KB`) into cacheable Vite vendor chunks. |
| 9 | **Deployment + Cloud Infra** | **Render Free (`$0/mo`)**: **`213.1 MiB`** loaded WS, **`215.5 MiB`** after EDA (`+2.4 MiB` net), **`317.8 MiB`** peak `eco` retrain WS locally (prior Docker `--memory=512m` peak was `347.2 MiB`), zero-warning `2.88 s` Vite build. | Column pruning (`usecols`), `float32` tensors, explicit `del` + `gc.collect()`, GZip + long-term vendor chunk caching. *(Still bound by Render Free `512 MiB` RAM, `0.1 vCPU`, ~50 s cold sleep wake.)* |
| 10 | **Scalability + System Design** | Hardened single-container ML platform handling interactive UI quotes/charts at sub-15 ms latency and sliding-window `eco` retraining (`<= ~55k` rows) safely inside `512 MiB` RAM. | Precomputed runtime caches (`_rt`), bounded LRU eviction, WAL persistence, streaming upload caps, and single-flight locks prevent memory spikes and race conditions. |

### Items 8–10: What Was Possible Up to Now vs. After Optimization

| Focus Area | Up to Now (Before Optimization) | Maximum Achieved Now (Render Free `$0/mo` Maxed Out) | Next Ceiling Requiring Paid / Multi-Service Infra |
|---|---|---|---|
| **8. APIs + Backend Architecture** | `/api/predict` took `243.5 ms` cold (DataFrame + 365-key `pd.Series` rebuild per call); `/api/predict/range` recomputed 31 days every request; `/api/cl/status` re-read 38k CSV rows (`102.6 ms`); no `GZipMiddleware`, rate limiting, upload size cap, or `/api/predict/score-validation` lock; full sort $O(L \log L)$ on drift lanes; `607.7 KB` monolithic JS bundle. | Zero-DataFrame NumPy inference (**`13.0–16.3 ms`** Python, **`12.84 ms`** HTTP LRU hit), 31-day forecast (**`2.27 ms`** cached), `get_master_summary()` **`0.34 ms`** cached, $O(L \log 6)$ `heapq.nlargest` audit, `deque` rate limits, streaming `25 MB` cap (`413`), GZip (`6.4 KB` EDA wire payload), single-flight scorer lock (`409`), `49.4 KB` app JS + split vendor chunks. | Dedicated GPU/worker queue (Celery/RQ + Redis) so full 8-model retraining never competes with HTTP request threads. |
| **9. Deployment + Cloud Infra** | Fit `512 MiB` (`213.1 MiB` idle, `347.2 MiB` Docker `eco` peak in 22.26 s), but unguarded uploads could OOM the container, unpruned CSV loads in EDA kept extra columns in memory, and crashes wiped active job state. | Pruned EDA columns + `float32` + `gc.collect()` holds steady WS at **`215.5 MiB`** after EDA (`317.8 MiB` peak during local `eco` retrain in `17.34 s`), streaming `25 MB` guard blocks OOM payloads (`413`), and SQLite `training_jobs` recovers interrupted jobs on container reboot. | Persistent managed volume / S3 + PostgreSQL + `>= 2 GB` RAM worker instance needed for in-cloud 8-model `fast`/`full` training (`>512 MiB`) and zero-sleep availability. |
| **10. Scalability + System Design** | Single-node monolith with fresh non-WAL SQLite connections, in-memory-only job tracking, no response caching (`~5–15` concurrent users), and `allow_origins=["*"]` with zero auth gates. | Cache-backed, WAL-indexed, crash-recoverable single-node architecture: LRU caching serves repeat quotes/charts in `2–13 ms`, WAL + indexes prevent SQLite lock contention, `ADMIN_API_KEY` + CORS + headers + path-traversal guards secure mutating endpoints for **`~25–40` concurrent users** within `0.1 vCPU`. | Horizontal auto-scaling (`1,000+` simultaneous uncached users) requires multi-replica stateless API pods behind a load balancer, shared Redis cache, PostgreSQL, and external ML workers. |