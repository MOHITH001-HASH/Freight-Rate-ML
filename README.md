# Freight Rate Prediction Challenge & Full-Stack ML Platform

End-to-end freight load rate (`posted_rate`) prediction pipeline and full-stack web application (**FastAPI + React + SQLite**) built on `train_test.csv` (48,000 Jan-Oct 2025 loads), `validation.csv` (12,000 Nov-Dec 2025 loads), and `december_chart_inputs.csv`.

## Key Data-Quality Findings & Modeling Solutions

1. **Regime-Switching Leakage Trap (`quote_signal`)**: `quote_signal` correlates with rate/mile at $r = +0.996$ in Jan/Feb/Mar/Jun/Sep, $r = -0.993$ in Apr/May/Jul/Oct, and $r \approx 0.00$ (i.i.d. noise around $2.05 \pm 0.22$) in August and throughout `validation.csv` (Nov-Dec), while being absent from `december_chart_inputs.csv`. We exclude `quote_signal` completely.
2. **Negative Weight Sign-Flips & Missingness**: 292 training and 145 validation loads have negative weights (`-47,500` to `-5,000` lb) whose rates scale with `abs(weight)`. We repair signs with `abs(weight)`, add a missingness flag, and impute missing values with the training median (`31,496` lb).
3. **Missing `market_index` & Row Noise**: Missing `market_index` values (374 train, 249 validation) are imputed using the same-day `daily_mi` mean, which also serves as a denoised macro market feature.
4. **Target Label Outliers (1.41%)**: 677 training loads (`0.16x-0.65x` or `1.65x-5.42x` equipment-distance medians) are uncorrelated with any feature and are filtered from training.
5. **Unseen Cities & Temporal Extrapolation**: `validation.csv` introduces 8 cities absent from `train_test.csv`. We model rate-per-mile (`posted_rate / distance`) via an alternating **Hybrid Temporal Decomposition**:
   - **Linear/Ridge Temporal Basis**: continuous drift (`t_year`), annual harmonics, `daily_mi`, `mi_row_diff`, day-of-week harmonics, and a quarter-end surge ramp (last 16 days of Mar/Jun/Sep/Dec).
   - **Non-Linear Ensemble on Extrapolation-Safe Spatial/Load Features**: **LightGBM (35%) + CatBoost (35%) + XGBoost (20%) + MLP (10%)**, averaged across 2 random seeds.

## Validation Results

| Model | Fold 1 (Jul-Aug) Clean RMSE | Fold 2 (Aug-Sep) Clean RMSE | Fold 3 (Sep-Oct) Clean RMSE | Fold 3 Clean MAE | Fold 3 Clean R2 | Unseen-City Clean RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Baseline LGBM (Raw, No Time Decomp.) | $149.22 | $161.29 | $163.49 | $113.15 | 0.98587 | N/A |
| Hybrid Ridge + MLP | $71.44 | $49.58 | $50.43 | $34.97 | 0.99866 | $54.62 |
| Hybrid Ridge + XGBoost | $89.53 | $45.33 | $45.69 | $31.65 | 0.99890 | $55.26 |
| Hybrid Ridge + LightGBM | $94.81 | $45.26 | $45.22 | $31.22 | 0.99892 | $55.33 |
| Hybrid Ridge + CatBoost | $85.96 | $44.21 | $45.44 | $31.50 | 0.99891 | $53.58 |
| **Hybrid Ensemble (35/35/20/10)** | **$87.72** | **$44.41** | **$45.14** | **$31.24** | **0.99892** | **$53.63** |

## Project Structure

- `data/`: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`
- `src/`: `features.py`, `validate.py`, `model_service.py`, `train_and_predict.py`, `generate_report.py`
- `backend/`: FastAPI application (`main.py`) & SQLite persistence (`db.py`)
- `frontend/`: React + Vite + Recharts interactive dashboard (built into `frontend/dist/`)
- `models/`: Persisted `ensemble_bundle.joblib` artifact (created on training)
- `app_data/`: Local SQLite database (`freight.db`) storing training runs and quote history
- `score.py`: Official validation and December chart script (`scorer_results/candidate_december.png`)


## Continuous Learning & Self-Updating Pipeline

- **Actuals Ingestion & Drift Audit (`POST /api/cl/audit`)**: Upload labeled actuals (`posted_rate` included) to evaluate the active Champion model before retraining—reporting clean/all RMSE, MAE, MAPE, bias, monthly/equipment/lane error breakdowns, and data-quality diagnostics (`quote_signal` trap, negative weights, outliers, unseen cities).
- **Expert Diagnosis Capture (`POST /api/cl/expert-report`)**: Record domain expert cause tags and rationale in SQLite and export downloadable `.md` post-mortem reports (`GET /api/cl/report/{audit_id}`).
- **Configurable Sliding-Window Retraining (`POST /api/cl/retrain`)**: Merges old + new actuals (deduplicated by `load_id`) and trims to the newest `6 / 10 / 12 / 18` months (e.g., dropping `Jan-Feb` when `Nov-Dec` arrives on a 10-month window).
- **Render-Free-Safe `eco` Mode**: Single-threaded `float32` LightGBM + Ridge temporal decomposition (`~22s`, verified peak **347.2 MiB** inside a `--memory=512m` Docker container), plus Champion-vs-Challenger comparison, 1-click rollback (`POST /api/cl/rollback`), and bundle export (`GET /api/cl/export-bundle`).
## How to Run

### 1. Setup & Train Model Bundle
```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt

python src/validate.py
python src/train_and_predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python src/generate_report.py
```

### 2. Launch Full-Stack Web Application
```bash
# Build frontend (already pre-built in frontend/dist)
cd frontend && npm install && npm run build && cd ..

# Start unified FastAPI + React app at http://127.0.0.1:8000
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```