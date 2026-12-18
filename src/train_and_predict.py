from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model_service import load_bundle, predict_dataframe, train_and_save_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ensemble bundle and/or generate validation & December predictions.")
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Skip training and score using existing models/ensemble_bundle.joblib (e.g. after src/retrain.py).",
    )
    args = parser.parse_args()

    if args.predict_only:
        bundle = load_bundle()
        meta = bundle["metadata"]
        print(f"Loaded existing bundle: {meta['run_id']} ({meta['mode']})")
    else:
        meta = train_and_save_bundle(
            mode="full",
            filter_outliers=True,
            holdout_start="2025-09-01",
            progress_cb=lambda pct, msg: print(f"[{pct:3d}%] {msg}"),
        )
        bundle = load_bundle()

    val_raw = pd.read_csv(DATA_DIR / "validation.csv")
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    dec_raw = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")

    val_res = predict_dataframe(bundle, val_raw, include_breakdown=False)
    pred_map = pd.Series(val_res["predicted_rate"], index=val_raw["load_id"].astype(str))
    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_map)
    assert out_val["predicted_rate"].isna().sum() == 0, "Missing load_id mappings!"
    out_val.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec_res = predict_dataframe(bundle, dec_raw, include_breakdown=False)
    out_dec = dec_raw[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out_dec["predicted_rate"] = dec_res["predicted_rate"]
    out_dec.to_csv(DATA_DIR / "december_chart_inputs.csv", index=False)

    summary = {
        "n_train_raw": meta["n_train_raw"],
        "n_train_inliers": meta["n_train_fit"],
        "n_train_outliers_filtered": meta["outliers_filtered"],
        "weight_median_imputed": meta["weight_median"],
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
        "time_basis_unscaled_coefs": meta["time_coefs"],
        "december_predictions": out_dec[["date", "predicted_rate"]].to_dict(orient="records"),
    }
    (REPORTS_DIR / "prediction_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved validation_predictions.csv, data/december_chart_inputs.csv, reports/prediction_summary.json")


if __name__ == "__main__":
    main()