from __future__ import annotations

import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

import sys
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from features import build_features, clean_dataframe
from validate import TIME_COLS, fit_hybrid_model, get_inlier_mask, predict_hybrid

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    train_raw = pd.read_csv(DATA_DIR / "train_test.csv")
    val_raw = pd.read_csv(DATA_DIR / "validation.csv")
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    dec_raw = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")

    train_raw["date"] = pd.to_datetime(train_raw["date"])
    train_raw["rpm"] = train_raw["posted_rate"] / train_raw["distance"]
    val_raw["date"] = pd.to_datetime(val_raw["date"])

    # Daily market_index lookup across Jan-Dec 2025 (from train_test.csv + validation.csv)
    combined_mi = pd.concat(
        [train_raw[["date", "market_index"]], val_raw[["date", "market_index"]]],
        ignore_index=True,
    )
    daily_mi_map = combined_mi.groupby("date")["market_index"].mean()
    weight_median = float(train_raw["weight"].abs().median())
    mi_median = float(train_raw["market_index"].median())

    train_clean = clean_dataframe(train_raw, daily_mi_map, weight_median, mi_median)
    val_clean = clean_dataframe(val_raw, daily_mi_map, weight_median, mi_median)

    inlier_mask = get_inlier_mask(train_clean)
    train_fit = train_clean[inlier_mask].copy()
    print(f"Training on {len(train_fit):,} clean loads (filtered {len(train_clean) - len(train_fit):,} target outliers).")

    # Build city coordinate lookup from train + val
    city_coords: dict[str, tuple[float, float]] = {}
    for df_src in (train_raw, val_raw):
        for _, row in df_src[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates().iterrows():
            city_coords[str(row["pickup"])] = (float(row["pickup_lat"]), float(row["pickup_lon"]))
        for _, row in df_src[["delivery", "delivery_lat", "delivery_lon"]].drop_duplicates().iterrows():
            city_coords[str(row["delivery"])] = (float(row["delivery_lat"]), float(row["delivery_lon"]))

    dec_enriched = dec_raw.copy()
    dec_enriched["pickup_lat"] = dec_enriched["pickup"].map(lambda c: city_coords[str(c)][0])
    dec_enriched["pickup_lon"] = dec_enriched["pickup"].map(lambda c: city_coords[str(c)][1])
    dec_enriched["delivery_lat"] = dec_enriched["delivery"].map(lambda c: city_coords[str(c)][0])
    dec_enriched["delivery_lon"] = dec_enriched["delivery"].map(lambda c: city_coords[str(c)][1])
    dec_clean = clean_dataframe(dec_enriched, daily_mi_map, weight_median, mi_median)

    X_tr_tree, X_tr_time = build_features(train_fit)
    X_va_tree, X_va_time = build_features(val_clean)
    X_de_tree, X_de_time = build_features(dec_clean)

    weights = {"lgb": 0.35, "cat": 0.35, "xgb": 0.20, "mlp": 0.10}
    seeds = [42, 1024]

    val_pred_total = np.zeros(len(val_clean), dtype=float)
    dec_pred_total = np.zeros(len(dec_clean), dtype=float)
    model_val_preds: dict[str, np.ndarray] = {}
    model_dec_preds: dict[str, np.ndarray] = {}
    ridge_coefs: list[np.ndarray] = []

    for mtype, w in weights.items():
        m_val = np.zeros(len(val_clean), dtype=float)
        m_dec = np.zeros(len(dec_clean), dtype=float)
        for seed in seeds:
            print(f"Fitting hybrid {mtype.upper()} (seed={seed})...")
            tp, bm = fit_hybrid_model(X_tr_tree, X_tr_time, train_fit["rpm"].values, mtype, seed=seed)
            m_val += predict_hybrid(tp, bm, mtype, X_va_tree, X_va_time, val_clean["distance"].values) / len(seeds)
            m_dec += predict_hybrid(tp, bm, mtype, X_de_tree, X_de_time, dec_clean["distance"].values) / len(seeds)
            if mtype == "lgb" and seed == seeds[0]:
                scaler = tp.named_steps["standardscaler"]
                ridge = tp.named_steps["ridge"]
                ridge_coefs = (ridge.coef_ / scaler.scale_).tolist()
        model_val_preds[mtype] = m_val
        model_dec_preds[mtype] = m_dec
        val_pred_total += w * m_val
        dec_pred_total += w * m_dec

    # Align strictly to template load_id order
    pred_map = pd.Series(np.round(val_pred_total, 2), index=val_raw["load_id"].astype(str))
    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_map)
    assert out_val["predicted_rate"].isna().sum() == 0, "Missing load_id mappings!"
    out_val.to_csv(ROOT / "validation_predictions.csv", index=False)

    # Save December chart inputs preserving exact 7-column order
    out_dec = dec_raw[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out_dec["predicted_rate"] = np.round(dec_pred_total, 2)
    out_dec.to_csv(DATA_DIR / "december_chart_inputs.csv", index=False)

    summary = {
        "n_train_raw": int(len(train_raw)),
        "n_train_inliers": int(len(train_fit)),
        "n_train_outliers_filtered": int(len(train_clean) - len(train_fit)),
        "weight_median_imputed": weight_median,
        "val_pred_stats": {
            "count": int(len(out_val)),
            "min": float(out_val["predicted_rate"].min()),
            "p25": float(out_val["predicted_rate"].quantile(0.25)),
            "median": float(out_val["predicted_rate"].median()),
            "mean": float(out_val["predicted_rate"].mean()),
            "p75": float(out_val["predicted_rate"].quantile(0.75)),
            "max": float(out_val["predicted_rate"].max()),
        },
        "dec_pred_stats": {
            "min": float(out_dec["predicted_rate"].min()),
            "mean": float(out_dec["predicted_rate"].mean()),
            "max": float(out_dec["predicted_rate"].max()),
        },
        "time_basis_unscaled_coefs": dict(zip(TIME_COLS, [float(x) for x in ridge_coefs])),
        "december_predictions": out_dec[["date", "predicted_rate"]].to_dict(orient="records"),
    }
    (REPORTS_DIR / "prediction_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved validation_predictions.csv, data/december_chart_inputs.csv, and reports/prediction_summary.json")


if __name__ == "__main__":
    main()

