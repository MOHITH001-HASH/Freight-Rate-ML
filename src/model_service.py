from __future__ import annotations

import json
import gc
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
BUNDLE_PATH = MODELS_DIR / "ensemble_bundle.joblib"

import sys
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import build_features, clean_dataframe, haversine_miles
from validate import TIME_COLS, fit_hybrid_model, get_inlier_mask, predict_hybrid

warnings.filterwarnings("ignore")

DEFAULT_WEIGHTS = {"lgb": 0.35, "cat": 0.35, "xgb": 0.20, "mlp": 0.10}
FAST_WEIGHTS = {"lgb": 0.38, "cat": 0.38, "xgb": 0.24}
ECO_WEIGHTS = {"lgb_eco": 1.0}


def _build_city_coords(train_raw: pd.DataFrame, val_raw: pd.DataFrame | None = None) -> tuple[dict[str, tuple[float, float]], set[str], set[str]]:
    train_cities = set(train_raw["pickup"].astype(str)) | set(train_raw["delivery"].astype(str))
    city_coords: dict[str, tuple[float, float]] = {}
    sources = [train_raw] + ([val_raw] if val_raw is not None else [])
    for df_src in sources:
        for _, row in df_src[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates().iterrows():
            city_coords[str(row["pickup"])] = (float(row["pickup_lat"]), float(row["pickup_lon"]))
        for _, row in df_src[["delivery", "delivery_lat", "delivery_lon"]].drop_duplicates().iterrows():
            city_coords[str(row["delivery"])] = (float(row["delivery_lat"]), float(row["delivery_lon"]))
    unseen_val_cities = set(city_coords.keys()) - train_cities
    return city_coords, train_cities, unseen_val_cities


def _estimate_daily_mi(date_ts: pd.Timestamp, daily_mi_dict: dict[str, float], global_mi_median: float) -> float:
    key = date_ts.strftime("%Y-%m-%d")
    if key in daily_mi_dict:
        return float(daily_mi_dict[key])
    # Fallback: match same day-of-week average in last 28 days of known daily_mi
    known_dates = sorted(daily_mi_dict.keys())
    if not known_dates:
        return global_mi_median
    target_dow = date_ts.dayofweek
    recent_same_dow = [
        daily_mi_dict[d]
        for d in known_dates[-28:]
        if pd.Timestamp(d).dayofweek == target_dow
    ]
    if recent_same_dow:
        return float(np.mean(recent_same_dow))
    return global_mi_median


def train_and_save_bundle(
    mode: str = "full",
    filter_outliers: bool = True,
    holdout_start: str = "2025-09-01",
    custom_weights: dict[str, float] | None = None,
    train_csv_path: Path | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """
    Train the hybrid temporal-decomposition ensemble, evaluate on a temporal holdout,
    retrain on 100% of training data, and persist the bundle to models/ensemble_bundle.joblib.
    """
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    def notify(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    notify(5, "Loading training and validation datasets...")
    train_path = train_csv_path or (DATA_DIR / "train_test.csv")
    train_raw = pd.read_csv(train_path)
    val_path = DATA_DIR / "validation.csv"
    val_raw = pd.read_csv(val_path) if val_path.is_file() else None

    train_raw["date"] = pd.to_datetime(train_raw["date"])
    train_raw["rpm"] = train_raw["posted_rate"] / train_raw["distance"]
    if val_raw is not None:
        val_raw["date"] = pd.to_datetime(val_raw["date"])

    city_coords, train_cities, unseen_val_cities = _build_city_coords(train_raw, val_raw)

    mi_frames = [train_raw[["date", "market_index"]]]
    if val_raw is not None:
        mi_frames.append(val_raw[["date", "market_index"]])
    daily_mi_series = pd.concat(mi_frames, ignore_index=True).groupby("date")["market_index"].mean()
    daily_mi_dict = {d.strftime("%Y-%m-%d"): float(v) for d, v in daily_mi_series.items() if pd.notna(v)}

    weight_median = float(train_raw["weight"].abs().median())
    mi_median = float(train_raw["market_index"].median())

    if mode == "eco":
        model_types = ["lgb_eco"]
        seeds = [42]
        weights = dict(custom_weights or ECO_WEIGHTS)
    elif mode == "fast":
        model_types = ["lgb", "cat", "xgb"]
        seeds = [42]
        weights = dict(custom_weights or FAST_WEIGHTS)
    else:
        model_types = ["lgb", "cat", "xgb", "mlp"]
        seeds = [42, 1024]
        weights = dict(custom_weights or DEFAULT_WEIGHTS)

    # Normalize weights over selected model_types
    weights = {k: float(weights.get(k, 0.0)) for k in model_types}
    w_sum = sum(weights.values())
    if w_sum <= 0:
        weights = {k: 1.0 / len(model_types) for k in model_types}
    else:
        weights = {k: v / w_sum for k, v in weights.items()}

    # 1. Temporal Holdout Evaluation
    notify(15, f"Running temporal holdout validation (cutoff >= {holdout_start})...")
    holdout_metrics: dict[str, Any] = {}
    cutoff = pd.Timestamp(holdout_start)
    tr_sub = train_raw[train_raw["date"] < cutoff].copy()
    va_sub = train_raw[train_raw["date"] >= cutoff].copy()

    if len(tr_sub) >= 1000 and len(va_sub) >= 200:
        tr_dmi = tr_sub.groupby("date")["market_index"].mean()
        va_dmi = va_sub.groupby("date")["market_index"].mean()
        w_med_sub = float(tr_sub["weight"].abs().median())
        mi_med_sub = float(tr_sub["market_index"].median())

        tr_c = clean_dataframe(tr_sub, tr_dmi, w_med_sub, mi_med_sub)
        va_c = clean_dataframe(va_sub, va_dmi, w_med_sub, mi_med_sub)
        tr_fit_sub = tr_c[get_inlier_mask(tr_c)].copy() if filter_outliers else tr_c

        Xtr_t, Xtr_m = build_features(tr_fit_sub)
        Xva_t, Xva_m = build_features(va_c)
        dist_va = va_c["distance"].values
        y_va = va_c["posted_rate"].values
        in_va = get_inlier_mask(va_c)

        ens_va = np.zeros(len(va_c), dtype=float)
        per_model_holdout = {}
        for idx, mt in enumerate(model_types):
            notify(20 + idx * 8, f"Validating {mt.upper()} on temporal holdout...")
            tp, bm = fit_hybrid_model(Xtr_t, Xtr_m, tr_fit_sub["rpm"].values, mt, seed=42)
            pred_mt = predict_hybrid(tp, bm, mt, Xva_t, Xva_m, dist_va)
            ens_va += weights[mt] * pred_mt
            per_model_holdout[mt] = {
                "clean_rmse": float(root_mean_squared_error(y_va[in_va], pred_mt[in_va])),
                "clean_mae": float(mean_absolute_error(y_va[in_va], pred_mt[in_va])),
                "clean_r2": float(r2_score(y_va[in_va], pred_mt[in_va])),
            }

        holdout_metrics = {
            "cutoff_date": holdout_start,
            "n_train_rows": int(len(tr_fit_sub)),
            "n_val_rows": int(len(va_c)),
            "clean_rmse": float(root_mean_squared_error(y_va[in_va], ens_va[in_va])),
            "clean_mae": float(mean_absolute_error(y_va[in_va], ens_va[in_va])),
            "clean_mape_pct": float(mean_absolute_percentage_error(y_va[in_va], ens_va[in_va]) * 100.0),
            "clean_r2": float(r2_score(y_va[in_va], ens_va[in_va])),
            "all_rmse": float(root_mean_squared_error(y_va, ens_va)),
            "all_mae": float(mean_absolute_error(y_va, ens_va)),
            "per_model": per_model_holdout,
        }

    # 2. Full Production Training
    notify(55, "Cleaning full training dataset...")
    train_clean = clean_dataframe(train_raw, daily_mi_series, weight_median, mi_median)
    inlier_mask = get_inlier_mask(train_clean)
    train_fit = train_clean[inlier_mask].copy() if filter_outliers else train_clean.copy()
    n_train_raw_count = int(len(train_raw))
    n_train_fit_count = int(len(train_fit))
    outliers_filtered = int(len(train_clean) - n_train_fit_count)

    X_tr_tree, X_tr_time = build_features(train_fit)
    X_tr_tree = X_tr_tree.astype(np.float32)
    X_tr_time = X_tr_time.astype(np.float32)
    y_fit_rpm = train_fit["rpm"].values.astype(np.float32)
    del train_raw, train_clean, train_fit
    gc.collect()
    trained_models: dict[str, list[dict[str, Any]]] = {mt: [] for mt in model_types}
    total_fits = len(model_types) * len(seeds)
    fit_idx = 0
    time_coefs: dict[str, float] = {}
    feature_importance: dict[str, float] = {}

    for mt in model_types:
        for seed in seeds:
            fit_idx += 1
            pct = 60 + int(32 * fit_idx / total_fits)
            notify(pct, f"Training full {mt.upper()} (seed={seed}) [{fit_idx}/{total_fits}]...")
            tp, bm = fit_hybrid_model(X_tr_tree, X_tr_time, y_fit_rpm, mt, seed=seed)
            trained_models[mt].append({"seed": seed, "time_pipe": tp, "base_model": bm})
            if mt in ("lgb", "lgb_eco") and seed == seeds[0]:
                scaler = tp.named_steps["standardscaler"]
                ridge = tp.named_steps["ridge"]
                time_coefs = {
                    col: float(coef)
                    for col, coef in zip(TIME_COLS, ridge.coef_ / scaler.scale_)
                }
                importances = bm.feature_importances_
                top_idx = np.argsort(importances)[::-1][:15]
                feature_importance = {
                    str(X_tr_tree.columns[i]): float(importances[i]) for i in top_idx
                }

    duration_sec = round(float(time.perf_counter() - t0), 2)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    metadata = {
        "run_id": run_id,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "filter_outliers": filter_outliers,
        "model_types": model_types,
        "seeds": seeds,
        "weights": weights,
        "n_train_raw": n_train_raw_count,
        "n_train_fit": n_train_fit_count,
        "outliers_filtered": outliers_filtered,
        "weight_median": weight_median,
        "mi_median": mi_median,
        "duration_sec": duration_sec,
        "holdout_metrics": holdout_metrics,
        "time_coefs": time_coefs,
        "feature_importance": feature_importance,
    }

    bundle = {
        "metadata": metadata,
        "models": trained_models,
        "city_coords": city_coords,
        "train_cities": sorted(train_cities),
        "unseen_val_cities": sorted(unseen_val_cities),
        "daily_mi_dict": daily_mi_dict,
    }

    notify(95, "Persisting model bundle to disk...")
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    notify(100, f"Training complete in {duration_sec}s ({run_id}).")
    return metadata


def load_bundle() -> dict[str, Any]:
    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(f"Model bundle not found at {BUNDLE_PATH}. Run training first.")
    return joblib.load(BUNDLE_PATH)


def predict_dataframe(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    include_breakdown: bool = False,
) -> dict[str, Any]:
    meta = bundle["metadata"]
    city_coords: dict[str, tuple[float, float]] = bundle["city_coords"]
    daily_mi_dict: dict[str, float] = bundle["daily_mi_dict"]
    weight_median: float = float(meta["weight_median"])
    mi_median: float = float(meta["mi_median"])
    weights: dict[str, float] = meta["weights"]

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])

    if "pickup_lat" not in work.columns or work["pickup_lat"].isna().any():
        work["pickup_lat"] = work["pickup"].map(lambda c: city_coords[str(c)][0])
        work["pickup_lon"] = work["pickup"].map(lambda c: city_coords[str(c)][1])
    if "delivery_lat" not in work.columns or work["delivery_lat"].isna().any():
        work["delivery_lat"] = work["delivery"].map(lambda c: city_coords[str(c)][0])
        work["delivery_lon"] = work["delivery"].map(lambda c: city_coords[str(c)][1])

    if "distance" not in work.columns or work["distance"].isna().any():
        hav = haversine_miles(
            work["pickup_lat"].values,
            work["pickup_lon"].values,
            work["delivery_lat"].values,
            work["delivery_lon"].values,
        )
        est = np.maximum(np.round(hav * 1.1822, 1), 70.0)
        if "distance" not in work.columns:
            work["distance"] = est
        else:
            work["distance"] = work["distance"].fillna(pd.Series(est, index=work.index))

    # Build daily_mi map merging uploaded dates + bundle dates
    combined_dmi = dict(daily_mi_dict)
    if "market_index" in work.columns:
        df_dmi = work.groupby("date")["market_index"].mean()
        for dt_val, mi_val in df_dmi.items():
            if pd.notna(mi_val):
                combined_dmi[dt_val.strftime("%Y-%m-%d")] = float(mi_val)

    # Fill any future/unseen dates via _estimate_daily_mi
    date_keys = work["date"].dt.strftime("%Y-%m-%d").unique()
    for dk in date_keys:
        if dk not in combined_dmi:
            combined_dmi[dk] = _estimate_daily_mi(pd.Timestamp(dk), daily_mi_dict, mi_median)

    dmi_series = pd.Series(
        {pd.Timestamp(k): v for k, v in combined_dmi.items()}
    )
    cleaned = clean_dataframe(work, dmi_series, weight_median, mi_median)
    X_tree, X_time = build_features(cleaned)
    distances = cleaned["distance"].values

    total_pred = np.zeros(len(cleaned), dtype=float)
    per_model_preds: dict[str, np.ndarray] = {}
    time_rpm_accum = np.zeros(len(cleaned), dtype=float)
    spatial_rpm_accum = np.zeros(len(cleaned), dtype=float)

    for mt, w in weights.items():
        entries = bundle["models"][mt]
        m_pred = np.zeros(len(cleaned), dtype=float)
        m_time_rpm = np.zeros(len(cleaned), dtype=float)
        m_spatial_rpm = np.zeros(len(cleaned), dtype=float)
        X_in = X_tree.values if mt == "mlp" else X_tree
        for entry in entries:
            tp = entry["time_pipe"]
            bm = entry["base_model"]
            t_rpm = tp.predict(X_time[TIME_COLS].values)
            s_rpm = bm.predict(X_in)
            m_time_rpm += t_rpm / len(entries)
            m_spatial_rpm += s_rpm / len(entries)
            m_pred += np.maximum((t_rpm + s_rpm) * distances, 1.0) / len(entries)
        per_model_preds[mt] = m_pred
        total_pred += w * m_pred
        time_rpm_accum += w * m_time_rpm
        spatial_rpm_accum += w * m_spatial_rpm

    result: dict[str, Any] = {
        "predicted_rate": np.round(total_pred, 2),
        "rate_per_mile": np.round(total_pred / distances, 4),
        "distance": distances,
        "cleaned_weight": cleaned["weight_clean"].values,
        "effective_market_index": cleaned["market_index_clean"].values,
        "weight_was_negative": cleaned["weight_was_negative"].values,
        "weight_missing": cleaned["weight_missing"].values,
        "temporal_component_rpm": np.round(time_rpm_accum, 4),
        "spatial_load_component_rpm": np.round(spatial_rpm_accum, 4),
    }
    if include_breakdown:
        result["per_model_preds"] = {k: np.round(v, 2) for k, v in per_model_preds.items()}
    return result


def compute_eda_payload() -> dict[str, Any]:
    train = pd.read_csv(DATA_DIR / "train_test.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    train["date"] = pd.to_datetime(train["date"])
    val["date"] = pd.to_datetime(val["date"])
    train["rpm"] = train["posted_rate"] / train["distance"]

    in_mask = get_inlier_mask(train)
    clean_tr = train[in_mask].copy()
    clean_tr["ym"] = clean_tr["date"].dt.to_period("M").astype(str)

    # Monthly quote_signal correlation trap
    monthly_qs = []
    for ym, g in clean_tr.groupby("ym"):
        monthly_qs.append({
            "month": ym,
            "corr_qs_rpm": round(float(g["quote_signal"].corr(g["rpm"])), 4),
            "mean_rpm": round(float(g["rpm"].mean()), 4),
            "mean_mi": round(float(g["market_index"].mean()), 4),
            "count": int(len(g)),
        })

    # Equipment breakdown
    eq_stats = []
    for eq in ["Dry Van", "Flatbed", "Reefer"]:
        sub_tr = clean_tr[clean_tr["equipment"] == eq]
        sub_va = val[val["equipment"] == eq]
        eq_stats.append({
            "equipment": eq,
            "train_count": int(len(sub_tr)),
            "val_count": int(len(sub_va)),
            "mean_rpm": round(float(sub_tr["rpm"].mean()), 3),
            "median_rate": round(float(sub_tr["posted_rate"].median()), 2),
            "qs_mean_jan": round(float(train[(train["date"].dt.month == 1) & (train["equipment"] == eq)]["quote_signal"].mean()), 4),
            "qs_mean_aug": round(float(train[(train["date"].dt.month == 8) & (train["equipment"] == eq)]["quote_signal"].mean()), 4),
            "qs_mean_val": round(float(sub_va["quote_signal"].mean()), 4),
        })

    # Daily clean rpm vs market_index (Jan-Oct)
    daily = clean_tr.groupby("date").agg(
        rpm=("rpm", "mean"),
        mi=("market_index", "mean"),
        count=("load_id", "count"),
    )
    daily_series = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "mean_rpm": round(float(r["rpm"]), 4),
            "mean_mi": round(float(r["mi"]), 4),
            "count": int(r["count"]),
        }
        for d, r in daily.iterrows()
    ]

    cv_metrics = {}
    cv_path = REPORTS_DIR / "cv_metrics.json"
    if cv_path.is_file():
        cv_metrics = json.loads(cv_path.read_text())

    train_cities = set(train["pickup"]) | set(train["delivery"])
    val_cities = set(val["pickup"]) | set(val["delivery"])

    return {
        "data_quality": {
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "train_date_range": [train["date"].min().strftime("%Y-%m-%d"), train["date"].max().strftime("%Y-%m-%d")],
            "val_date_range": [val["date"].min().strftime("%Y-%m-%d"), val["date"].max().strftime("%Y-%m-%d")],
            "train_negative_weights": int((train["weight"] < 0).sum()),
            "val_negative_weights": int((val["weight"] < 0).sum()),
            "train_missing_weights": int(train["weight"].isna().sum()),
            "val_missing_weights": int(val["weight"].isna().sum()),
            "train_missing_market_index": int(train["market_index"].isna().sum()),
            "val_missing_market_index": int(val["market_index"].isna().sum()),
            "train_outliers": int((~in_mask).sum()),
            "train_outlier_pct": round(float((~in_mask).mean() * 100.0), 2),
            "train_cities": len(train_cities),
            "val_cities": len(val_cities),
            "unseen_val_cities": sorted(list(val_cities - train_cities)),
        },
        "monthly_quote_signal": monthly_qs,
        "equipment_stats": eq_stats,
        "daily_series": daily_series,
        "cv_metrics": cv_metrics,
    }
