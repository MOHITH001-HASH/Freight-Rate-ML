from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCE_DATE = pd.Timestamp("2025-01-01")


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


def _quarter_day_offsets(dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute (days_to_quarter_end, days_since_quarter_start) in O(U + N) by
    computing PeriodIndex once per unique calendar date instead of per row.
    """
    norm = dates.dt.normalize()
    codes, uniques = pd.factorize(norm, sort=False)
    if len(uniques) == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    q_idx = pd.PeriodIndex(uniques, freq="Q")
    to_qe_u = (q_idx.end_time.normalize() - uniques).days.to_numpy(dtype=np.int32)
    from_qs_u = (uniques - q_idx.start_time.normalize()).days.to_numpy(dtype=np.int32)
    return to_qe_u[codes], from_qs_u[codes]


def compute_days_to_quarter_end(dates: pd.Series) -> np.ndarray:
    return _quarter_day_offsets(dates)[0]


def compute_days_since_quarter_start(dates: pd.Series) -> np.ndarray:
    return _quarter_day_offsets(dates)[1]


def clean_dataframe(
    df: pd.DataFrame,
    daily_mi_map: pd.Series | None = None,
    weight_median: float | None = None,
    global_mi_median: float | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(out["date"]):
        out["date"] = pd.to_datetime(out["date"])

    # Drop spoofed/regime-switching leakage feature if present
    if "quote_signal" in out.columns:
        out = out.drop(columns=["quote_signal"])

    # Clean negative weight sign-flip corruptions
    w = out["weight"]
    out["weight_missing"] = w.isna().astype(np.float32)
    out["weight_was_negative"] = (w < 0).astype(np.float32)
    w_abs = w.abs()
    if weight_median is not None:
        w_abs = w_abs.fillna(weight_median)
    out["weight_clean"] = w_abs.astype(np.float32)

    # Clean market_index using same-day daily market mean
    if "market_index" in out.columns:
        mi = out["market_index"]
        out["mi_missing"] = mi.isna().astype(np.float32)
        if daily_mi_map is None:
            daily_mi_map = out.groupby("date")["market_index"].mean()
        dmi = out["date"].map(daily_mi_map)
        if global_mi_median is not None:
            dmi = dmi.fillna(global_mi_median)
        mi_clean = mi.fillna(dmi)
        if global_mi_median is not None:
            mi_clean = mi_clean.fillna(global_mi_median)
        out["daily_mi"] = dmi.astype(np.float32)
        out["market_index_clean"] = mi_clean.astype(np.float32)
    else:
        out["mi_missing"] = np.float32(0.0)
        dmi = out["date"].map(daily_mi_map) if daily_mi_map is not None else global_mi_median
        out["daily_mi"] = np.asarray(dmi, dtype=np.float32)
        out["market_index_clean"] = out["daily_mi"]

    return out


def build_features(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns float32 feature matrices (halves memory footprint during training/scoring):
      X_tree: Extrapolation-safe features for GBDTs (no raw doy/month that clamp after Oct 31).
      X_time: Linear/periodic temporal & market basis for linear trend + seasonal + quarter-end model.
    """
    dt = df_clean["date"]
    t_days = (dt - REFERENCE_DATE).dt.days.to_numpy(dtype=np.float32)
    t_year = t_days / np.float32(365.0)

    days_to_qe_i, days_from_qs_i = _quarter_day_offsets(dt)
    days_to_qe = days_to_qe_i.astype(np.float32)
    days_from_qs = days_from_qs_i.astype(np.float32)

    qe_ramp_16 = np.clip(1.0 - days_to_qe / 16.0, 0.0, 1.0).astype(np.float32)
    qe_ramp_10 = np.clip(1.0 - days_to_qe / 10.0, 0.0, 1.0).astype(np.float32)
    qs_decay_5 = np.clip(1.0 - days_from_qs / 5.0, 0.0, 1.0).astype(np.float32)

    dist = df_clean["distance"].to_numpy(dtype=np.float32)
    p_lat = df_clean["pickup_lat"].to_numpy(dtype=np.float32)
    p_lon = df_clean["pickup_lon"].to_numpy(dtype=np.float32)
    d_lat = df_clean["delivery_lat"].to_numpy(dtype=np.float32)
    d_lon = df_clean["delivery_lon"].to_numpy(dtype=np.float32)

    hav = haversine_miles(p_lat, p_lon, d_lat, d_lon).astype(np.float32)
    bsin, bcos = bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)
    bsin = bsin.astype(np.float32)
    bcos = bcos.astype(np.float32)

    sqrt_dist = np.sqrt(dist)
    w_clean = df_clean["weight_clean"].to_numpy(dtype=np.float32)
    dlat = d_lat - p_lat
    dlon = d_lon - p_lon
    mi_clean = df_clean["market_index_clean"].to_numpy(dtype=np.float32)
    daily_mi = df_clean["daily_mi"].to_numpy(dtype=np.float32)
    mi_diff = mi_clean - daily_mi
    dow = dt.dt.dayofweek.to_numpy(dtype=np.float32)
    dow_ang = np.float32(2.0 * np.pi / 7.0) * dow
    dow_sin = np.sin(dow_ang).astype(np.float32)
    dow_cos = np.cos(dow_ang).astype(np.float32)
    eq_arr = df_clean["equipment"].to_numpy()

    X_tree = pd.DataFrame(
        {
            "distance": dist,
            "log_distance": np.log(dist),
            "sqrt_distance": sqrt_dist,
            "inv_distance": 1.0 / dist,
            "inv_sqrt_distance": 1.0 / sqrt_dist,
            "haversine_dist": hav,
            "circuity": dist / np.maximum(hav, 1.0),
            "is_min_dist": (dist <= 70.1).astype(np.float32),
            "weight_clean": w_clean,
            "weight_klb": w_clean / np.float32(1000.0),
            "weight_missing": df_clean["weight_missing"].to_numpy(dtype=np.float32),
            "pickup_lat": p_lat,
            "pickup_lon": p_lon,
            "delivery_lat": d_lat,
            "delivery_lon": d_lon,
            "dlat": dlat,
            "dlon": dlon,
            "abs_dlat": np.abs(dlat),
            "abs_dlon": np.abs(dlon),
            "mid_lat": np.float32(0.5) * (p_lat + d_lat),
            "mid_lon": np.float32(0.5) * (p_lon + d_lon),
            "bearing_sin": bsin,
            "bearing_cos": bcos,
            "market_index_clean": mi_clean,
            "daily_mi": daily_mi,
            "mi_row_diff": mi_diff,
            "mi_missing": df_clean["mi_missing"].to_numpy(dtype=np.float32),
            "dow": dow,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "days_to_qe": np.minimum(days_to_qe, np.float32(30.0)),
            "qe_ramp_16": qe_ramp_16,
            "qe_ramp_10": qe_ramp_10,
            "qs_decay_5": qs_decay_5,
            "eq_Dry Van": (eq_arr == "Dry Van").astype(np.float32),
            "eq_Flatbed": (eq_arr == "Flatbed").astype(np.float32),
            "eq_Reefer": (eq_arr == "Reefer").astype(np.float32),
        },
        index=df_clean.index,
    )

    ann_ang = np.float32(2.0 * np.pi) * t_year
    X_time = pd.DataFrame(
        {
            "t_year": t_year,
            "daily_mi": daily_mi,
            "mi_row_diff": mi_diff,
            "qe_ramp_16": qe_ramp_16,
            "qe_ramp_10": qe_ramp_10,
            "qe_ramp_sq": qe_ramp_16 * qe_ramp_16,
            "qs_decay_5": qs_decay_5,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "ann_sin1": np.sin(ann_ang).astype(np.float32),
            "ann_cos1": np.cos(ann_ang).astype(np.float32),
        },
        index=df_clean.index,
    )

    return X_tree, X_time