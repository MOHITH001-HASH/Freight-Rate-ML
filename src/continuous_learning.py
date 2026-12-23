from __future__ import annotations

import gc
import heapq
import os
import shutil
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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
APP_DATA_DIR = ROOT / "app_data"
MASTER_CSV_PATH = APP_DATA_DIR / "master_labeled_data.csv"
PREV_BUNDLE_PATH = ROOT / "models" / "ensemble_bundle.prev.joblib"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import haversine_miles
from model_service import BUNDLE_PATH, load_bundle, predict_dataframe, train_and_save_bundle
from validate import get_inlier_mask


_MASTER_SUMMARY_LOCK = threading.Lock()
_MASTER_SUMMARY_CACHE: dict[str, Any] = {"sig": None, "summary": None}


def ensure_master_dataset() -> Path:
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not MASTER_CSV_PATH.is_file():
        shutil.copy2(DATA_DIR / "train_test.csv", MASTER_CSV_PATH)
    return MASTER_CSV_PATH


def get_master_summary() -> dict[str, Any]:
    path = ensure_master_dataset()
    st = path.stat()
    sig = (st.st_mtime_ns, st.st_size)
    with _MASTER_SUMMARY_LOCK:
        if _MASTER_SUMMARY_CACHE["sig"] == sig and _MASTER_SUMMARY_CACHE["summary"] is not None:
            return _MASTER_SUMMARY_CACHE["summary"]

    df = pd.read_csv(path, usecols=["date", "posted_rate"])
    df["date"] = pd.to_datetime(df["date"])
    df["ym"] = df["date"].dt.to_period("M").astype(str)
    monthly = (
        df.groupby("ym")
        .agg(count=("posted_rate", "count"), mean_rate=("posted_rate", "mean"))
        .reset_index()
        .sort_values("ym")
    )
    summary = {
        "total_rows": int(len(df)),
        "start_date": df["date"].min().strftime("%Y-%m-%d"),
        "end_date": df["date"].max().strftime("%Y-%m-%d"),
        "months": [
            {
                "month": str(r["ym"]),
                "count": int(r["count"]),
                "mean_rate": round(float(r["mean_rate"]), 2),
            }
            for _, r in monthly.iterrows()
        ],
    }
    with _MASTER_SUMMARY_LOCK:
        _MASTER_SUMMARY_CACHE["sig"] = sig
        _MASTER_SUMMARY_CACHE["summary"] = summary
    return summary


def _enrich_coordinates_and_distance(df: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    city_coords: dict[str, tuple[float, float]] = bundle["city_coords"]
    out = df.copy()
    if "pickup_lat" not in out.columns or out["pickup_lat"].isna().any():
        unknown_p = sorted(set(out["pickup"].astype(str)) - set(city_coords.keys()))
        if unknown_p:
            raise ValueError(f"Unknown pickup cities missing coordinates: {unknown_p[:5]}")
        out["pickup_lat"] = out["pickup"].map(lambda c: city_coords[str(c)][0])
        out["pickup_lon"] = out["pickup"].map(lambda c: city_coords[str(c)][1])
    if "delivery_lat" not in out.columns or out["delivery_lat"].isna().any():
        unknown_d = sorted(set(out["delivery"].astype(str)) - set(city_coords.keys()))
        if unknown_d:
            raise ValueError(f"Unknown delivery cities missing coordinates: {unknown_d[:5]}")
        out["delivery_lat"] = out["delivery"].map(lambda c: city_coords[str(c)][0])
        out["delivery_lon"] = out["delivery"].map(lambda c: city_coords[str(c)][1])
    if "distance" not in out.columns or out["distance"].isna().any():
        hav = haversine_miles(
            out["pickup_lat"].values,
            out["pickup_lon"].values,
            out["delivery_lat"].values,
            out["delivery_lon"].values,
        )
        est = np.maximum(np.round(hav * 1.1822, 1), 70.0)
        if "distance" not in out.columns:
            out["distance"] = est
        else:
            out["distance"] = out["distance"].fillna(pd.Series(est, index=out.index))
    return out


def audit_actuals_dataframe(bundle: dict[str, Any], raw_df: pd.DataFrame) -> dict[str, Any]:
    required = {"pickup", "delivery", "equipment", "weight", "date", "posted_rate"}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"Uploaded CSV missing required columns: {sorted(missing)}")

    df = _enrich_coordinates_and_distance(raw_df, bundle)
    df["date"] = pd.to_datetime(df["date"])
    df["posted_rate"] = pd.to_numeric(df["posted_rate"], errors="coerce")
    df = df.dropna(subset=["posted_rate", "date"]).copy()
    if len(df) == 0:
        raise ValueError("No valid labeled rows found in uploaded CSV.")

    df["rpm"] = df["posted_rate"] / df["distance"]
    preds = predict_dataframe(bundle, df, include_breakdown=False)
    df["predicted_rate"] = preds["predicted_rate"]
    df["error"] = df["posted_rate"] - df["predicted_rate"]
    df["abs_error"] = df["error"].abs()
    df["ym"] = df["date"].dt.to_period("M").astype(str)

    in_mask = get_inlier_mask(df)
    y_all = df["posted_rate"].values
    p_all = df["predicted_rate"].values

    overall = {
        "n_rows": int(len(df)),
        "date_range": [df["date"].min().strftime("%Y-%m-%d"), df["date"].max().strftime("%Y-%m-%d")],
        "all_rmse": round(float(root_mean_squared_error(y_all, p_all)), 2),
        "all_mae": round(float(mean_absolute_error(y_all, p_all)), 2),
        "all_mape_pct": round(float(mean_absolute_percentage_error(y_all, p_all) * 100.0), 2),
        "all_r2": round(float(r2_score(y_all, p_all)), 5) if len(df) > 1 else 0.0,
        "mean_bias": round(float(df["error"].mean()), 2),
        "n_inliers": int(in_mask.sum()),
        "n_outliers": int((~in_mask).sum()),
    }
    if in_mask.sum() > 1:
        overall["clean_rmse"] = round(float(root_mean_squared_error(y_all[in_mask], p_all[in_mask])), 2)
        overall["clean_mae"] = round(float(mean_absolute_error(y_all[in_mask], p_all[in_mask])), 2)
        overall["clean_mape_pct"] = round(float(mean_absolute_percentage_error(y_all[in_mask], p_all[in_mask]) * 100.0), 2)
        overall["clean_r2"] = round(float(r2_score(y_all[in_mask], p_all[in_mask])), 5)
        overall["clean_bias"] = round(float(df.loc[in_mask, "error"].mean()), 2)
    else:
        overall["clean_rmse"] = overall["all_rmse"]
        overall["clean_mae"] = overall["all_mae"]
        overall["clean_mape_pct"] = overall["all_mape_pct"]
        overall["clean_r2"] = overall["all_r2"]
        overall["clean_bias"] = overall["mean_bias"]

    clean_df = df[in_mask].copy() if in_mask.sum() > 0 else df.copy()

    monthly = []
    for ym, g in clean_df.groupby("ym"):
        monthly.append({
            "month": str(ym),
            "count": int(len(g)),
            "rmse": round(float(root_mean_squared_error(g["posted_rate"], g["predicted_rate"])), 2),
            "mae": round(float(mean_absolute_error(g["posted_rate"], g["predicted_rate"])), 2),
            "bias": round(float(g["error"].mean()), 2),
            "mean_actual": round(float(g["posted_rate"].mean()), 2),
            "mean_pred": round(float(g["predicted_rate"].mean()), 2),
        })

    equipment_breakdown = []
    for eq, g in clean_df.groupby("equipment"):
        equipment_breakdown.append({
            "equipment": str(eq),
            "count": int(len(g)),
            "rmse": round(float(root_mean_squared_error(g["posted_rate"], g["predicted_rate"])), 2),
            "mae": round(float(mean_absolute_error(g["posted_rate"], g["predicted_rate"])), 2),
            "bias": round(float(g["error"].mean()), 2),
        })

    clean_df["dist_bucket"] = pd.cut(
        clean_df["distance"],
        bins=[0, 300, 800, 1500, 10000],
        labels=["<300 mi", "300-800 mi", "800-1500 mi", "1500+ mi"],
    )
    distance_breakdown = []
    for db, g in clean_df.groupby("dist_bucket", observed=False):
        if len(g) == 0:
            continue
        distance_breakdown.append({
            "bucket": str(db),
            "count": int(len(g)),
            "rmse": round(float(root_mean_squared_error(g["posted_rate"], g["predicted_rate"])), 2),
            "mae": round(float(mean_absolute_error(g["posted_rate"], g["predicted_rate"])), 2),
            "bias": round(float(g["error"].mean()), 2),
        })

    clean_df["lane"] = clean_df["pickup"].astype(str) + " -> " + clean_df["delivery"].astype(str)
    top_error_lanes = heapq.nlargest(
        6,
        (
            {
                "lane": str(lane),
                "count": int(len(g)),
                "mae": round(float(g["abs_error"].mean()), 2),
                "bias": round(float(g["error"].mean()), 2),
            }
            for lane, g in clean_df.groupby("lane")
            if len(g) >= 2
        ),
        key=lambda x: x["mae"],
    )

    train_cities = set(bundle.get("train_cities", []))
    new_cities = sorted((set(df["pickup"].astype(str)) | set(df["delivery"].astype(str))) - train_cities)

    qs_corr = None
    if "quote_signal" in df.columns and df["quote_signal"].notna().sum() > 10:
        c = clean_df["quote_signal"].corr(clean_df["rpm"])
        qs_corr = round(float(c), 4) if pd.notna(c) else None

    data_quality = {
        "negative_weights": int((pd.to_numeric(raw_df["weight"], errors="coerce") < 0).sum()),
        "missing_weights": int(pd.to_numeric(raw_df["weight"], errors="coerce").isna().sum()),
        "missing_market_index": int(pd.to_numeric(raw_df["market_index"], errors="coerce").isna().sum()) if "market_index" in raw_df.columns else int(len(raw_df)),
        "target_outliers": int((~in_mask).sum()),
        "unseen_cities": new_cities,
        "quote_signal_corr": qs_corr,
    }

    # Automated root-cause diagnostics
    diagnostics: list[str] = []
    if abs(overall["clean_bias"]) > 15.0:
        direction = "under-predicted" if overall["clean_bias"] > 0 else "over-predicted"
        diagnostics.append(
            f"Systematic temporal/market drift: model {direction} clean loads by ${abs(overall['clean_bias']):.2f} on average."
        )
    else:
        diagnostics.append(
            f"Overall calibration remained tight (clean mean bias ${overall['clean_bias']:+.2f}, clean RMSE ${overall['clean_rmse']:.2f})."
        )

    if equipment_breakdown:
        worst_eq = max(equipment_breakdown, key=lambda x: x["mae"])
        diagnostics.append(
            f"Highest segment error in {worst_eq['equipment']} loads (MAE ${worst_eq['mae']:.2f}, bias ${worst_eq['bias']:+.2f})."
        )

    if data_quality["negative_weights"] > 0 or data_quality["target_outliers"] > 0:
        diagnostics.append(
            f"Data-quality anomalies repaired: {data_quality['negative_weights']} negative weights, "
            f"{data_quality['missing_market_index']} missing market_index rows, and {data_quality['target_outliers']} extreme label outliers flagged."
        )
    if new_cities:
        diagnostics.append(
            f"Geographic expansion: {len(new_cities)} unseen cities present ({', '.join(new_cities[:5])})."
        )
    if qs_corr is not None:
        diagnostics.append(
            f"quote_signal trap check: Pearson r={qs_corr:+.3f} vs rate/mile in new batch (remains safely excluded)."
        )

    return {
        "overall": overall,
        "monthly": monthly,
        "equipment_breakdown": equipment_breakdown,
        "distance_breakdown": distance_breakdown,
        "top_error_lanes": top_error_lanes,
        "data_quality": data_quality,
        "diagnostics": diagnostics,
    }


def merge_and_slice_window(
    master_df: pd.DataFrame,
    new_df: pd.DataFrame,
    window_months: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    m = master_df.copy()
    n = new_df.copy()
    m["date"] = pd.to_datetime(m["date"])
    n["date"] = pd.to_datetime(n["date"])

    merged = pd.concat([m, n], ignore_index=True)
    if "load_id" in merged.columns:
        has_id = merged["load_id"].notna() & (merged["load_id"].astype(str) != "")
        with_id = merged[has_id].drop_duplicates(subset=["load_id"], keep="last")
        without_id = merged[~has_id]
        merged = pd.concat([with_id, without_id], ignore_index=True)

    merged = merged.sort_values("date").reset_index(drop=True)
    merged["ym"] = merged["date"].dt.to_period("M").astype(str)
    all_months = sorted(merged["ym"].unique())

    max_date = merged["date"].max()
    if window_months and window_months > 0:
        # e.g. max_date=2025-12-31, window_months=10 -> cutoff=2025-03-01 (drops Jan-Feb, keeps Mar-Dec)
        cutoff_month_start = (max_date.to_period("M") - (window_months - 1)).to_timestamp()
        kept = merged[merged["date"] >= cutoff_month_start].copy()
    else:
        cutoff_month_start = merged["date"].min()
        kept = merged.copy()

    kept_months = sorted(kept["ym"].unique())
    dropped_months = [mm for mm in all_months if mm not in kept_months]
    info = {
        "window_months": int(window_months),
        "cutoff_date": cutoff_month_start.strftime("%Y-%m-%d"),
        "rows_before_trim": int(len(merged)),
        "rows_kept": int(len(kept)),
        "rows_dropped": int(len(merged) - len(kept)),
        "kept_months": kept_months,
        "dropped_months": dropped_months,
        "date_range": [kept["date"].min().strftime("%Y-%m-%d"), kept["date"].max().strftime("%Y-%m-%d")],
    }
    kept = kept.drop(columns=["ym"])
    kept["date"] = kept["date"].dt.strftime("%Y-%m-%d")
    return kept, info


def retrain_with_sliding_window(
    pending_csv_path: Path,
    window_months: int = 10,
    mode: str = "eco",
    filter_outliers: bool = True,
    auto_promote: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    def notify(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    notify(5, "Merging existing labeled history with newly audited actuals...")
    master_path = ensure_master_dataset()
    master_df = pd.read_csv(master_path)
    new_df = pd.read_csv(pending_csv_path)

    old_bundle = load_bundle() if BUNDLE_PATH.is_file() else None
    if old_bundle is not None:
        new_df = _enrich_coordinates_and_distance(new_df, old_bundle)
        if BUNDLE_PATH.is_file():
            shutil.copy2(BUNDLE_PATH, PREV_BUNDLE_PATH)

    trimmed_df, window_info = merge_and_slice_window(master_df, new_df, window_months)
    # Persist updated rolling master dataset atomically and invalidate summary cache
    tmp_master = master_path.with_name(f"{master_path.name}.tmp")
    trimmed_df.to_csv(tmp_master, index=False)
    os.replace(tmp_master, master_path)
    with _MASTER_SUMMARY_LOCK:
        _MASTER_SUMMARY_CACHE["sig"] = None
        _MASTER_SUMMARY_CACHE["summary"] = None

    # Evaluate old Champion on the last 30-60 days (or on new_df) before replacing
    dates_dt = pd.to_datetime(trimmed_df["date"])
    holdout_cutoff = (dates_dt.max() - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    champion_metrics: dict[str, Any] = {}
    if old_bundle is not None:
        notify(10, "Evaluating current Champion model on newest holdout slice...")
        eval_df = trimmed_df[dates_dt >= pd.Timestamp(holdout_cutoff)].copy()
        eval_df["date"] = pd.to_datetime(eval_df["date"])
        eval_df["rpm"] = eval_df["posted_rate"] / eval_df["distance"]
        in_m = get_inlier_mask(eval_df)
        preds_old = predict_dataframe(old_bundle, eval_df, include_breakdown=False)["predicted_rate"]
        y_ev = eval_df["posted_rate"].values
        champion_metrics = {
            "run_id": old_bundle["metadata"]["run_id"],
            "clean_rmse": round(float(root_mean_squared_error(y_ev[in_m], preds_old[in_m])), 2),
            "clean_mae": round(float(mean_absolute_error(y_ev[in_m], preds_old[in_m])), 2),
            "clean_r2": round(float(r2_score(y_ev[in_m], preds_old[in_m])), 5),
        }

    del master_df, new_df, old_bundle
    gc.collect()

    meta = train_and_save_bundle(
        mode=mode,
        filter_outliers=filter_outliers,
        holdout_start=holdout_cutoff,
        train_csv_path=master_path,
        progress_cb=progress_cb,
    )

    challenger_hm = meta.get("holdout_metrics") or {}
    challenger_rmse = challenger_hm.get("clean_rmse")
    champion_rmse = champion_metrics.get("clean_rmse")

    promoted = True
    if not auto_promote and champion_rmse is not None and challenger_rmse is not None:
        if challenger_rmse > champion_rmse * 1.05 and PREV_BUNDLE_PATH.is_file():
            shutil.copy2(PREV_BUNDLE_PATH, BUNDLE_PATH)
            promoted = False

    return {
        "window_info": window_info,
        "champion_metrics": champion_metrics,
        "challenger_metadata": meta,
        "promoted": promoted,
        "can_rollback": PREV_BUNDLE_PATH.is_file(),
    }