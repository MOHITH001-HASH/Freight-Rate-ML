from __future__ import annotations

import gc
import json
import os
import time
import warnings
from datetime import date, datetime, timezone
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

from features import REFERENCE_DATE, bearing_sin_cos, build_features, clean_dataframe, haversine_miles
from validate import TIME_COLS, fit_hybrid_model, get_inlier_mask, predict_hybrid

_REF_DATE: date = REFERENCE_DATE.date()
_Q_END_MD = ((3, 31), (6, 30), (9, 30), (12, 31))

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


def _atomic_joblib_dump(bundle: dict[str, Any], dest: Path) -> None:
    """Persist bundle without transient runtime caches using atomic temp-file swap."""
    payload = {k: v for k, v in bundle.items() if k != "_rt"}
    tmp_path = dest.with_name(f"{dest.name}.tmp")
    joblib.dump(payload, tmp_path, compress=3)
    os.replace(tmp_path, dest)


def _attach_runtime_cache(bundle: dict[str, Any]) -> dict[str, Any]:
    """Attach O(1) lookup caches (dmi_series, 7-slot dow fallback, unseen city set)."""
    if "_rt" in bundle:
        return bundle
    daily_mi_dict: dict[str, float] = bundle.get("daily_mi_dict", {})
    mi_median = float(bundle["metadata"]["mi_median"])
    dmi_series = pd.Series(
        {pd.Timestamp(k): float(v) for k, v in daily_mi_dict.items()},
        dtype=np.float32,
    )
    dow_buckets: list[list[float]] = [[] for _ in range(7)]
    for k in sorted(daily_mi_dict.keys())[-28:]:
        dow_buckets[date.fromisoformat(k).weekday()].append(float(daily_mi_dict[k]))
    dow_fallback = [
        float(np.mean(b)) if b else mi_median
        for b in dow_buckets
    ]
    bundle["_rt"] = {
        "dmi_series": dmi_series,
        "dow_fallback": dow_fallback,
        "unseen_set": set(bundle.get("unseen_val_cities", [])),
    }
    return bundle


def _estimate_daily_mi(
    date_ts: pd.Timestamp | date | str,
    daily_mi_dict: dict[str, float],
    global_mi_median: float,
    rt: dict[str, Any] | None = None,
) -> float:
    if isinstance(date_ts, str):
        key = date_ts[:10]
        dow = date.fromisoformat(key).weekday()
    elif isinstance(date_ts, pd.Timestamp):
        key = date_ts.strftime("%Y-%m-%d")
        dow = int(date_ts.dayofweek)
    else:
        key = date_ts.isoformat()
        dow = date_ts.weekday()

    if key in daily_mi_dict:
        return float(daily_mi_dict[key])
    if rt is not None and "dow_fallback" in rt:
        return float(rt["dow_fallback"][dow])

    known_dates = sorted(daily_mi_dict.keys())
    if not known_dates:
        return global_mi_median
    recent_same_dow = [
        daily_mi_dict[d]
        for d in known_dates[-28:]
        if date.fromisoformat(d).weekday() == dow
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
    _atomic_joblib_dump(bundle, BUNDLE_PATH)
    notify(100, f"Training complete in {duration_sec}s ({run_id}).")
    return metadata


def load_bundle() -> dict[str, Any]:
    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(f"Model bundle not found at {BUNDLE_PATH}. Run training first.")
    return _attach_runtime_cache(joblib.load(BUNDLE_PATH))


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

    # Reuse prebuilt bundle daily_mi Series; only materialize overridden or unseen dates
    rt = _attach_runtime_cache(bundle)["_rt"]
    dmi_series: pd.Series = rt["dmi_series"]
    extra_dmi: dict[pd.Timestamp, float] = {}
    if "market_index" in work.columns:
        df_dmi = work.groupby("date")["market_index"].mean()
        for dt_val, mi_val in df_dmi.items():
            if pd.notna(mi_val):
                extra_dmi[pd.Timestamp(dt_val)] = float(mi_val)

    for dt_val in work["date"].unique():
        ts_val = pd.Timestamp(dt_val)
        dk = ts_val.strftime("%Y-%m-%d")
        if dk not in daily_mi_dict and ts_val not in extra_dmi:
            extra_dmi[ts_val] = _estimate_daily_mi(dk, daily_mi_dict, mi_median, rt=rt)

    if extra_dmi:
        dmi_series = pd.Series(extra_dmi, dtype=np.float32).combine_first(dmi_series)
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


def predict_fast_rows(
    bundle: dict[str, Any],
    rows: list[dict[str, Any]],
    include_breakdown: bool = False,
) -> dict[str, Any]:
    """
    Zero-DataFrame NumPy inference path for single quotes and 1-120 day forecasts.
    Eliminates per-request pandas object construction and Timestamp indexing overhead.
    """
    n = len(rows)
    if n == 0:
        raise ValueError("predict_fast_rows requires at least one row")

    meta = bundle["metadata"]
    rt = _attach_runtime_cache(bundle)["_rt"]
    city_coords: dict[str, tuple[float, float]] = bundle["city_coords"]
    daily_mi_dict: dict[str, float] = bundle["daily_mi_dict"]
    weight_median = float(meta["weight_median"])
    mi_median = float(meta["mi_median"])
    weights: dict[str, float] = meta["weights"]

    p_lat = np.empty(n, dtype=np.float32)
    p_lon = np.empty(n, dtype=np.float32)
    d_lat = np.empty(n, dtype=np.float32)
    d_lon = np.empty(n, dtype=np.float32)
    dist = np.empty(n, dtype=np.float32)
    raw_dist_supplied = np.empty(n, dtype=np.float32)
    need_dist_est = np.zeros(n, dtype=bool)
    raw_w = np.empty(n, dtype=np.float64)
    raw_mi = np.empty(n, dtype=np.float64)
    mi_explicit_nan = np.zeros(n, dtype=np.float32)
    t_days = np.empty(n, dtype=np.float32)
    dow = np.empty(n, dtype=np.float32)
    days_to_qe = np.empty(n, dtype=np.float32)
    days_from_qs = np.empty(n, dtype=np.float32)
    eq_dry = np.zeros(n, dtype=np.float32)
    eq_flat = np.zeros(n, dtype=np.float32)
    eq_reef = np.zeros(n, dtype=np.float32)

    date_keys: list[str] = []
    date_mi_sums: dict[str, list[float]] = {}

    for i, r in enumerate(rows):
        if "pickup_lat" in r and r["pickup_lat"] is not None:
            p_lat[i] = float(r["pickup_lat"])
            p_lon[i] = float(r["pickup_lon"])
        else:
            p_lat[i], p_lon[i] = city_coords[str(r["pickup"])]

        if "delivery_lat" in r and r["delivery_lat"] is not None:
            d_lat[i] = float(r["delivery_lat"])
            d_lon[i] = float(r["delivery_lon"])
        else:
            d_lat[i], d_lon[i] = city_coords[str(r["delivery"])]

        dv = r.get("distance")
        if dv is None or (isinstance(dv, float) and np.isnan(dv)):
            need_dist_est[i] = True
            raw_dist_supplied[i] = 0.0
        else:
            raw_dist_supplied[i] = float(dv)

        wv = r.get("weight")
        raw_w[i] = np.nan if wv is None else float(wv)

        dk = str(r["date"])[:10]
        date_keys.append(dk)
        mv = r.get("market_index")
        if mv is None:
            raw_mi[i] = np.nan
            explicit_mi_nan = False
        elif isinstance(mv, float) and np.isnan(mv):
            raw_mi[i] = np.nan
            explicit_mi_nan = True
        else:
            mv_f = float(mv)
            raw_mi[i] = mv_f
            explicit_mi_nan = False
            date_mi_sums.setdefault(dk, []).append(mv_f)
        if explicit_mi_nan:
            mi_explicit_nan[i] = 1.0

        dt = date.fromisoformat(dk)
        t_days[i] = float((dt - _REF_DATE).days)
        dow[i] = float(dt.weekday())
        q = (dt.month - 1) // 3
        q_start = date(dt.year, q * 3 + 1, 1)
        qe_m, qe_d = _Q_END_MD[q]
        q_end = date(dt.year, qe_m, qe_d)
        days_to_qe[i] = float((q_end - dt).days)
        days_from_qs[i] = float((dt - q_start).days)

        eq = r.get("equipment")
        if eq == "Dry Van":
            eq_dry[i] = 1.0
        elif eq == "Flatbed":
            eq_flat[i] = 1.0
        elif eq == "Reefer":
            eq_reef[i] = 1.0

    hav = haversine_miles(p_lat, p_lon, d_lat, d_lon).astype(np.float32)
    if need_dist_est.any():
        est_dist = np.maximum(np.round(hav * np.float32(1.1822), 1), np.float32(70.0))
        dist = np.where(need_dist_est, est_dist, raw_dist_supplied).astype(np.float32)
    else:
        dist = raw_dist_supplied.astype(np.float32)

    daily_mi = np.empty(n, dtype=np.float32)
    resolved_dmi: dict[str, float] = {}
    for i, dk in enumerate(date_keys):
        if dk not in resolved_dmi:
            if dk in date_mi_sums:
                resolved_dmi[dk] = float(np.mean(date_mi_sums[dk]))
            else:
                resolved_dmi[dk] = _estimate_daily_mi(dk, daily_mi_dict, mi_median, rt=rt)
        daily_mi[i] = np.float32(resolved_dmi[dk])

    w_neg = (raw_w < 0).astype(np.int8)
    w_miss = (np.isnan(raw_w) | (raw_w == 0)).astype(np.float32)
    w_abs = np.abs(raw_w)
    w_clean = np.where(np.isnan(w_abs) | (w_abs == 0), weight_median, w_abs).astype(np.float32)

    mi_miss = mi_explicit_nan
    mi_clean = np.where(np.isnan(raw_mi), daily_mi, raw_mi).astype(np.float32)
    mi_diff = (mi_clean - daily_mi).astype(np.float32)

    t_year = (t_days / np.float32(365.0)).astype(np.float32)
    qe_ramp_16 = np.clip(1.0 - days_to_qe / 16.0, 0.0, 1.0).astype(np.float32)
    qe_ramp_10 = np.clip(1.0 - days_to_qe / 10.0, 0.0, 1.0).astype(np.float32)
    qs_decay_5 = np.clip(1.0 - days_from_qs / 5.0, 0.0, 1.0).astype(np.float32)

    bsin, bcos = bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)
    bsin = bsin.astype(np.float32)
    bcos = bcos.astype(np.float32)

    sqrt_dist = np.sqrt(dist).astype(np.float32)
    dlat = (d_lat - p_lat).astype(np.float32)
    dlon = (d_lon - p_lon).astype(np.float32)
    dow_ang = (np.float32(2.0 * np.pi / 7.0) * dow).astype(np.float32)
    dow_sin = np.sin(dow_ang).astype(np.float32)
    dow_cos = np.cos(dow_ang).astype(np.float32)

    X_tree = np.column_stack([
        dist,
        np.log(dist).astype(np.float32),
        sqrt_dist,
        (np.float32(1.0) / dist).astype(np.float32),
        (np.float32(1.0) / sqrt_dist).astype(np.float32),
        hav,
        (dist / np.maximum(hav, np.float32(1.0))).astype(np.float32),
        (dist <= 70.1).astype(np.float32),
        w_clean,
        (w_clean / np.float32(1000.0)).astype(np.float32),
        w_miss,
        p_lat,
        p_lon,
        d_lat,
        d_lon,
        dlat,
        dlon,
        np.abs(dlat).astype(np.float32),
        np.abs(dlon).astype(np.float32),
        (np.float32(0.5) * (p_lat + d_lat)).astype(np.float32),
        (np.float32(0.5) * (p_lon + d_lon)).astype(np.float32),
        bsin,
        bcos,
        mi_clean,
        daily_mi,
        mi_diff,
        mi_miss,
        dow,
        dow_sin,
        dow_cos,
        np.minimum(days_to_qe, np.float32(30.0)).astype(np.float32),
        qe_ramp_16,
        qe_ramp_10,
        qs_decay_5,
        eq_dry,
        eq_flat,
        eq_reef,
    ])

    ann_ang = (np.float32(2.0 * np.pi) * t_year).astype(np.float32)
    X_time = np.column_stack([
        t_year,
        daily_mi,
        mi_diff,
        qe_ramp_16,
        qe_ramp_10,
        (qe_ramp_16 * qe_ramp_16).astype(np.float32),
        qs_decay_5,
        dow_sin,
        dow_cos,
        np.sin(ann_ang).astype(np.float32),
        np.cos(ann_ang).astype(np.float32),
    ])

    dist_f64 = dist.astype(np.float64)
    total_pred = np.zeros(n, dtype=np.float64)
    per_model_preds: dict[str, np.ndarray] = {}
    time_rpm_accum = np.zeros(n, dtype=np.float64)
    spatial_rpm_accum = np.zeros(n, dtype=np.float64)

    for mt, w in weights.items():
        entries = bundle["models"][mt]
        m_pred = np.zeros(n, dtype=np.float64)
        m_time_rpm = np.zeros(n, dtype=np.float64)
        m_spatial_rpm = np.zeros(n, dtype=np.float64)
        inv_k = 1.0 / len(entries)
        for entry in entries:
            t_rpm = entry["time_pipe"].predict(X_time)
            s_rpm = entry["base_model"].predict(X_tree)
            m_time_rpm += t_rpm * inv_k
            m_spatial_rpm += s_rpm * inv_k
            m_pred += np.maximum((t_rpm + s_rpm) * dist_f64, 1.0) * inv_k
        per_model_preds[mt] = m_pred
        total_pred += w * m_pred
        time_rpm_accum += w * m_time_rpm
        spatial_rpm_accum += w * m_spatial_rpm

    result: dict[str, Any] = {
        "predicted_rate": np.round(total_pred, 2),
        "rate_per_mile": np.round(total_pred / dist_f64, 4),
        "distance": dist_f64,
        "cleaned_weight": w_clean.astype(np.float64),
        "effective_market_index": mi_clean.astype(np.float64),
        "weight_was_negative": w_neg,
        "weight_missing": w_miss,
        "temporal_component_rpm": np.round(time_rpm_accum, 4),
        "spatial_load_component_rpm": np.round(spatial_rpm_accum, 4),
    }
    if include_breakdown:
        result["per_model_preds"] = {k: np.round(v, 2) for k, v in per_model_preds.items()}
    return result


def compute_eda_payload() -> dict[str, Any]:
    tr_cols = [
        "load_id", "date", "pickup", "delivery",
        "distance", "weight", "equipment",
        "market_index", "quote_signal", "posted_rate",
    ]
    va_cols = [
        "date", "pickup", "delivery",
        "weight", "equipment", "market_index", "quote_signal",
    ]
    train = pd.read_csv(DATA_DIR / "train_test.csv", usecols=tr_cols)
    val = pd.read_csv(DATA_DIR / "validation.csv", usecols=va_cols)
    train["date"] = pd.to_datetime(train["date"])
    val["date"] = pd.to_datetime(val["date"])
    train["rpm"] = (train["posted_rate"] / train["distance"]).astype(np.float32)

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

    payload = {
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
    del train, val, clean_tr, in_mask
    gc.collect()
    return payload
