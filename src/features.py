from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCE_DATE = pd.Timestamp("2025-01-01")
QUARTER_ENDS = pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])
QUARTER_STARTS = pd.to_datetime(["2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01"])


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    radius = 3958.8
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_sin_cos(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2_r - lon1_r
    x = np.sin(dlon) * np.cos(lat2_r)
    y = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    angle = np.arctan2(x, y)
    return np.sin(angle), np.cos(angle)


def compute_days_to_quarter_end(dates: pd.Series) -> np.ndarray:
    diffs = np.column_stack([(qe - dates).dt.days.values for qe in QUARTER_ENDS])
    diffs = np.where(diffs >= 0, diffs, 999)
    return diffs.min(axis=1)


def compute_days_since_quarter_start(dates: pd.Series) -> np.ndarray:
    diffs = np.column_stack([(dates - qs).dt.days.values for qs in QUARTER_STARTS])
    diffs = np.where(diffs >= 0, diffs, 999)
    return diffs.min(axis=1)


def clean_dataframe(
    df: pd.DataFrame,
    daily_mi_map: pd.Series | None = None,
    weight_median: float | None = None,
    global_mi_median: float | None = None,
) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    # Drop spoofed/regime-switching leakage feature if present
    if "quote_signal" in out.columns:
        out = out.drop(columns=["quote_signal"])

    # Clean negative weight sign-flip corruptions
    out["weight_missing"] = out["weight"].isna().astype(np.float32)
    out["weight_was_negative"] = (out["weight"] < 0).astype(np.float32)
    out["weight_clean"] = out["weight"].abs()
    if weight_median is not None:
        out["weight_clean"] = out["weight_clean"].fillna(weight_median)

    # Clean market_index using same-day daily market mean
    if "market_index" in out.columns:
        out["mi_missing"] = out["market_index"].isna().astype(np.float32)
        if daily_mi_map is None:
            daily_mi_map = out.groupby("date")["market_index"].mean()
        out["daily_mi"] = out["date"].map(daily_mi_map)
        if global_mi_median is not None:
            out["daily_mi"] = out["daily_mi"].fillna(global_mi_median)
        out["market_index_clean"] = out["market_index"].fillna(out["daily_mi"])
        if global_mi_median is not None:
            out["market_index_clean"] = out["market_index_clean"].fillna(global_mi_median)
    else:
        out["mi_missing"] = 0.0
        out["daily_mi"] = out["date"].map(daily_mi_map) if daily_mi_map is not None else global_mi_median
        out["market_index_clean"] = out["daily_mi"]

    return out


def build_features(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      X_tree: Extrapolation-safe features for GBDTs (no raw doy/month that clamp after Oct 31).
      X_time: Linear/periodic temporal & market basis for linear trend + seasonal + quarter-end model.
    """
    dt = df_clean["date"]
    t_days = (dt - REFERENCE_DATE).dt.days.astype(float).values
    t_year = t_days / 365.0

    days_to_qe = compute_days_to_quarter_end(dt).astype(float)
    days_from_qs = compute_days_since_quarter_start(dt).astype(float)

    # Smooth quarter-end surge ramp (peaks in last ~16 days of Mar, Jun, Sep, Dec)
    qe_ramp_16 = np.clip(1.0 - days_to_qe / 16.0, 0.0, 1.0)
    qe_ramp_10 = np.clip(1.0 - days_to_qe / 10.0, 0.0, 1.0)
    qs_decay_5 = np.clip(1.0 - days_from_qs / 5.0, 0.0, 1.0)

    dist = df_clean["distance"].astype(float).values
    hav = haversine_miles(
        df_clean["pickup_lat"].values,
        df_clean["pickup_lon"].values,
        df_clean["delivery_lat"].values,
        df_clean["delivery_lon"].values,
    )
    bsin, bcos = bearing_sin_cos(
        df_clean["pickup_lat"].values,
        df_clean["pickup_lon"].values,
        df_clean["delivery_lat"].values,
        df_clean["delivery_lon"].values,
    )

    X_tree = pd.DataFrame(index=df_clean.index)
    X_tree["distance"] = dist
    X_tree["log_distance"] = np.log(dist)
    X_tree["sqrt_distance"] = np.sqrt(dist)
    X_tree["inv_distance"] = 1.0 / dist
    X_tree["inv_sqrt_distance"] = 1.0 / np.sqrt(dist)
    X_tree["haversine_dist"] = hav
    X_tree["circuity"] = dist / np.maximum(hav, 1.0)
    X_tree["is_min_dist"] = (dist <= 70.1).astype(np.float32)

    X_tree["weight_clean"] = df_clean["weight_clean"].astype(float).values
    X_tree["weight_klb"] = X_tree["weight_clean"] / 1000.0
    X_tree["weight_missing"] = df_clean["weight_missing"].values

    X_tree["pickup_lat"] = df_clean["pickup_lat"].values
    X_tree["pickup_lon"] = df_clean["pickup_lon"].values
    X_tree["delivery_lat"] = df_clean["delivery_lat"].values
    X_tree["delivery_lon"] = df_clean["delivery_lon"].values
    X_tree["dlat"] = X_tree["delivery_lat"] - X_tree["pickup_lat"]
    X_tree["dlon"] = X_tree["delivery_lon"] - X_tree["pickup_lon"]
    X_tree["abs_dlat"] = np.abs(X_tree["dlat"])
    X_tree["abs_dlon"] = np.abs(X_tree["dlon"])
    X_tree["mid_lat"] = 0.5 * (X_tree["pickup_lat"] + X_tree["delivery_lat"])
    X_tree["mid_lon"] = 0.5 * (X_tree["pickup_lon"] + X_tree["delivery_lon"])
    X_tree["bearing_sin"] = bsin
    X_tree["bearing_cos"] = bcos

    X_tree["market_index_clean"] = df_clean["market_index_clean"].values
    X_tree["daily_mi"] = df_clean["daily_mi"].values
    X_tree["mi_row_diff"] = X_tree["market_index_clean"] - X_tree["daily_mi"]
    X_tree["mi_missing"] = df_clean["mi_missing"].values

    X_tree["dow"] = dt.dt.dayofweek.values
    X_tree["dow_sin"] = np.sin(2.0 * np.pi * X_tree["dow"] / 7.0)
    X_tree["dow_cos"] = np.cos(2.0 * np.pi * X_tree["dow"] / 7.0)
    X_tree["days_to_qe"] = np.minimum(days_to_qe, 30.0)
    X_tree["qe_ramp_16"] = qe_ramp_16
    X_tree["qe_ramp_10"] = qe_ramp_10
    X_tree["qs_decay_5"] = qs_decay_5

    for eq in ["Dry Van", "Flatbed", "Reefer"]:
        X_tree[f"eq_{eq}"] = (df_clean["equipment"] == eq).astype(np.float32).values

    # Linear temporal basis for trend + quarter-end + market extrapolation
    X_time = pd.DataFrame(index=df_clean.index)
    X_time["t_year"] = t_year
    X_time["daily_mi"] = df_clean["daily_mi"].values
    X_time["mi_row_diff"] = df_clean["market_index_clean"].values - df_clean["daily_mi"].values
    X_time["qe_ramp_16"] = qe_ramp_16
    X_time["qe_ramp_10"] = qe_ramp_10
    X_time["qe_ramp_sq"] = qe_ramp_16 ** 2
    X_time["qs_decay_5"] = qs_decay_5
    X_time["dow_sin"] = X_tree["dow_sin"].values
    X_time["dow_cos"] = X_tree["dow_cos"].values
    X_time["ann_sin1"] = np.sin(2.0 * np.pi * t_year)
    X_time["ann_cos1"] = np.cos(2.0 * np.pi * t_year)

    return X_tree, X_time
