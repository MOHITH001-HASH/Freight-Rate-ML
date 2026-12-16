from __future__ import annotations

import json
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

import sys
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from features import build_features, clean_dataframe

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TIME_COLS = [
    "t_year", "daily_mi", "mi_row_diff",
    "qe_ramp_16", "qe_ramp_10", "qe_ramp_sq",
    "qs_decay_5", "dow_sin", "dow_cos",
    "ann_sin1", "ann_cos1",
]


def get_inlier_mask(df: pd.DataFrame) -> np.ndarray:
    dist_bin = pd.cut(df["distance"], bins=[0, 150, 300, 500, 800, 1200, 1800, 3500])
    med_rpm = df.groupby(["equipment", dist_bin], observed=False)["rpm"].transform("median")
    rel = df["rpm"] / med_rpm
    return ((rel >= 0.65) & (rel <= 1.65)).values


def fit_hybrid_model(
    X_tr_tree: pd.DataFrame,
    X_tr_time: pd.DataFrame,
    y_tr_rpm: np.ndarray,
    model_type: str,
    seed: int = 42,
):
    Xt = X_tr_time[TIME_COLS].values
    time_pipe = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
    time_pipe.fit(Xt, y_tr_rpm)
    pred_time = time_pipe.predict(Xt)

    def make_base():
        if model_type == "lgb_eco":
            return lgb.LGBMRegressor(
                n_estimators=450,
                learning_rate=0.045,
                num_leaves=31,
                max_bin=127,
                min_child_samples=30,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=seed,
                n_jobs=1,
                verbose=-1,
            )
        if model_type == "lgb":
            return lgb.LGBMRegressor(
                n_estimators=800,
                learning_rate=0.035,
                num_leaves=63,
                min_child_samples=30,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
        if model_type == "xgb":
            return xgb.XGBRegressor(
                n_estimators=800,
                learning_rate=0.035,
                max_depth=6,
                min_child_weight=20,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=seed,
                n_jobs=-1,
                tree_method="hist",
            )
        if model_type == "cat":
            return CatBoostRegressor(
                iterations=1100,
                learning_rate=0.045,
                depth=6,
                l2_leaf_reg=5.0,
                random_seed=seed,
                verbose=0,
                thread_count=-1,
            )
        if model_type == "mlp":
            return make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(128, 64),
                    alpha=0.05,
                    max_iter=150,
                    early_stopping=True,
                    random_state=seed,
                ),
            )
        raise ValueError(f"Unknown model_type: {model_type}")

    X_in = X_tr_tree.values if model_type == "mlp" else X_tr_tree
    base_model = None
    for _ in range(2):
        base_model = make_base()
        base_model.fit(X_in, y_tr_rpm - pred_time)
        time_pipe.fit(Xt, y_tr_rpm - base_model.predict(X_in))
        pred_time = time_pipe.predict(Xt)

    return time_pipe, base_model


def predict_hybrid(time_pipe, base_model, model_type: str, X_tree: pd.DataFrame, X_time: pd.DataFrame, distance: np.ndarray) -> np.ndarray:
    X_in = X_tree.values if model_type == "mlp" else X_tree
    pred_rpm = time_pipe.predict(X_time[TIME_COLS].values) + base_model.predict(X_in)
    return np.maximum(pred_rpm * distance, 1.0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_eda_plots(raw: pd.DataFrame) -> None:
    # 1. quote_signal trap plot
    df = raw.copy()
    df["ym"] = df["date"].dt.to_period("M").astype(str)
    in_mask = get_inlier_mask(df)
    clean_df = df[in_mask]

    monthly_corr = []
    months = sorted(clean_df["ym"].unique())
    for ym in months:
        sub = clean_df[clean_df["ym"] == ym]
        monthly_corr.append(sub["quote_signal"].corr(sub["rpm"]))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=180)
    colors = ["#0B6E4F" if c > 0.5 else ("#C0392B" if c < -0.5 else "#6C7A89") for c in monthly_corr]
    axes[0].bar(months, monthly_corr, color=colors, edgecolor="#2C3E50", linewidth=0.5)
    axes[0].axhline(0, color="#2C3E50", linewidth=0.8)
    axes[0].set_title("Monthly Correlation: quote_signal vs. Rate/Mile (Clean Loads)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Pearson r")
    axes[0].set_ylim(-1.12, 1.12)
    axes[0].tick_params(axis="x", rotation=40)
    axes[0].grid(axis="y", alpha=0.3)

    # Compare quote_signal by equipment in Jan (leaked), Aug (noise), and Validation Nov-Dec (noise)
    val = pd.read_csv(DATA_DIR / "validation.csv")
    jan = df[df["date"].dt.month == 1]
    aug = df[df["date"].dt.month == 8]
    eqs = ["Dry Van", "Flatbed", "Reefer"]
    x = np.arange(len(eqs))
    w = 0.25
    axes[1].bar(x - w, [jan[jan["equipment"] == e]["quote_signal"].mean() for e in eqs], width=w, label="Train Jan (Leaked +r)", color="#0B6E4F")
    axes[1].bar(x, [aug[aug["equipment"] == e]["quote_signal"].mean() for e in eqs], width=w, label="Train Aug (Noise)", color="#6C7A89")
    axes[1].bar(x + w, [val[val["equipment"] == e]["quote_signal"].mean() for e in eqs], width=w, label="Validation Nov-Dec (Noise)", color="#E67E22")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(eqs)
    axes[1].set_ylim(1.85, 2.30)
    axes[1].set_title("Mean quote_signal by Equipment: Train vs. Validation", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Mean quote_signal")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_quote_signal_trap.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Data quality & temporal drift plot
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=180)
    rel = clean_df["rpm"] / clean_df.groupby("equipment")["rpm"].transform("median")
    all_rel = df["rpm"] / df.groupby("equipment")["rpm"].transform("median")
    axes[0].hist(np.clip(all_rel, 0.1, 4.0), bins=80, color="#064A56", alpha=0.85, edgecolor="white")
    axes[0].axvline(0.65, color="#C0392B", linestyle="--", linewidth=1.3, label="Inlier bounds (0.65x - 1.65x)")
    axes[0].axvline(1.65, color="#C0392B", linestyle="--", linewidth=1.3)
    axes[0].set_yscale("log")
    axes[0].set_title("Rate/Mile Relative to Equipment Median (Log Count)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Relative Rate/Mile Ratio")
    axes[0].set_ylabel("Load Count (log scale)")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    daily = clean_df.groupby("date").agg(rpm=("rpm", "mean"), mi=("market_index", "mean"))
    axes[1].plot(daily.index, daily["rpm"], color="#064A56", linewidth=1.2, label="Daily Mean Rate/Mile ($/mi)")
    axes[1].plot(daily.index, 1.55 + 0.55 * daily["mi"], color="#D35400", linewidth=1.0, alpha=0.75, label="Scaled Daily market_index")
    axes[1].set_title("Daily Clean Rate/Mile vs. Market Index (Jan-Oct 2025)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("$/mi (or scaled index)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_data_quality.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    raw = pd.read_csv(DATA_DIR / "train_test.csv")
    raw["date"] = pd.to_datetime(raw["date"])
    raw["rpm"] = raw["posted_rate"] / raw["distance"]

    print("Generating EDA diagnostic plots...")
    make_eda_plots(raw)

    folds = [
        ("Fold 1 (Jul-Aug)", "2025-07-01", "2025-09-01"),
        ("Fold 2 (Aug-Sep)", "2025-08-01", "2025-10-01"),
        ("Fold 3 (Sep-Oct)", "2025-09-01", "2025-11-01"),
    ]

    model_types = ["lgb", "cat", "xgb", "mlp"]
    weights = {"lgb": 0.35, "cat": 0.35, "xgb": 0.20, "mlp": 0.10}

    temporal_results = {m: [] for m in model_types + ["ensemble", "baseline_notime_lgb"]}

    print("\n=== RUNNING EXPANDING TEMPORAL VALIDATION ===")
    for fname, vs, ve in folds:
        tr_df = raw[raw["date"] < vs].copy()
        va_df = raw[(raw["date"] >= vs) & (raw["date"] < ve)].copy()
        tr_dmi = tr_df.groupby("date")["market_index"].mean()
        va_dmi = va_df.groupby("date")["market_index"].mean()
        w_med = tr_df["weight"].abs().median()
        mi_med = tr_df["market_index"].median()

        tr_c = clean_dataframe(tr_df, tr_dmi, w_med, mi_med)
        va_c = clean_dataframe(va_df, va_dmi, w_med, mi_med)
        tr_fit = tr_c[get_inlier_mask(tr_c)].copy()

        Xtr_t, Xtr_m = build_features(tr_fit)
        Xva_t, Xva_m = build_features(va_c)
        dist_va = va_c["distance"].values
        y_va = va_c["posted_rate"].values
        in_va = get_inlier_mask(va_c)

        # Baseline: pure LGBM on raw train without temporal decomposition
        Xtr_raw_t, _ = build_features(tr_c)
        base_lgb = lgb.LGBMRegressor(
            n_estimators=700, learning_rate=0.04, num_leaves=63, min_child_samples=30,
            random_state=42, n_jobs=-1, verbose=-1
        )
        base_lgb.fit(Xtr_raw_t, tr_c["rpm"].values)
        pred_base = np.maximum(base_lgb.predict(Xva_t) * dist_va, 1.0)
        temporal_results["baseline_notime_lgb"].append({
            "fold": fname,
            "all": compute_metrics(y_va, pred_base),
            "clean": compute_metrics(y_va[in_va], pred_base[in_va]),
        })

        fold_preds = {}
        for mt in model_types:
            tp, bm = fit_hybrid_model(Xtr_t, Xtr_m, tr_fit["rpm"].values, mt, seed=42)
            fold_preds[mt] = predict_hybrid(tp, bm, mt, Xva_t, Xva_m, dist_va)
            temporal_results[mt].append({
                "fold": fname,
                "all": compute_metrics(y_va, fold_preds[mt]),
                "clean": compute_metrics(y_va[in_va], fold_preds[mt][in_va]),
            })

        ens_pred = sum(weights[mt] * fold_preds[mt] for mt in model_types)
        temporal_results["ensemble"].append({
            "fold": fname,
            "all": compute_metrics(y_va, ens_pred),
            "clean": compute_metrics(y_va[in_va], ens_pred[in_va]),
        })
        print(
            f"{fname}: BaseLGB_clean={temporal_results['baseline_notime_lgb'][-1]['clean']['rmse']:.2f} | "
            f"LGB={temporal_results['lgb'][-1]['clean']['rmse']:.2f}, "
            f"CAT={temporal_results['cat'][-1]['clean']['rmse']:.2f}, "
            f"XGB={temporal_results['xgb'][-1]['clean']['rmse']:.2f}, "
            f"MLP={temporal_results['mlp'][-1]['clean']['rmse']:.2f}, "
            f"ENS={temporal_results['ensemble'][-1]['clean']['rmse']:.2f} "
            f"(ALL RMSE={temporal_results['ensemble'][-1]['all']['rmse']:.2f}, R2_clean={temporal_results['ensemble'][-1]['clean']['r2']:.5f})"
        )

    # Unseen-city Group validation (8 held-out cities from both pickup & delivery)
    print("\n=== RUNNING UNSEEN-CITY VALIDATION (8 HELD-OUT CITIES) ===")
    all_cities = sorted(set(raw["pickup"]) | set(raw["delivery"]))
    rng = np.random.RandomState(42)
    held_cities = set(rng.choice(all_cities, size=8, replace=False))
    tr_city = raw[~raw["pickup"].isin(held_cities) & ~raw["delivery"].isin(held_cities)].copy()
    va_city = raw[raw["pickup"].isin(held_cities) | raw["delivery"].isin(held_cities)].copy()
    dmi = raw.groupby("date")["market_index"].mean()
    w_med = tr_city["weight"].abs().median()
    mi_med = tr_city["market_index"].median()
    tr_cc = clean_dataframe(tr_city, dmi, w_med, mi_med)
    va_cc = clean_dataframe(va_city, dmi, w_med, mi_med)
    tr_cc_fit = tr_cc[get_inlier_mask(tr_cc)].copy()
    Xtr_t, Xtr_m = build_features(tr_cc_fit)
    Xva_t, Xva_m = build_features(va_cc)
    dist_vc = va_cc["distance"].values
    y_vc = va_cc["posted_rate"].values
    in_vc = get_inlier_mask(va_cc)

    unseen_results = {"held_cities": sorted(list(held_cities)), "n_val_rows": int(len(va_cc))}
    city_preds = {}
    for mt in model_types:
        tp, bm = fit_hybrid_model(Xtr_t, Xtr_m, tr_cc_fit["rpm"].values, mt, seed=42)
        city_preds[mt] = predict_hybrid(tp, bm, mt, Xva_t, Xva_m, dist_vc)
        unseen_results[mt] = {
            "all": compute_metrics(y_vc, city_preds[mt]),
            "clean": compute_metrics(y_vc[in_vc], city_preds[mt][in_vc]),
        }
    ens_city = sum(weights[mt] * city_preds[mt] for mt in model_types)
    unseen_results["ensemble"] = {
        "all": compute_metrics(y_vc, ens_city),
        "clean": compute_metrics(y_vc[in_vc], ens_city[in_vc]),
    }
    print(f"Unseen-City Ensemble: CLEAN RMSE={unseen_results['ensemble']['clean']['rmse']:.2f}, MAE={unseen_results['ensemble']['clean']['mae']:.2f}, MAPE={unseen_results['ensemble']['clean']['mape_pct']:.2f}%, R2={unseen_results['ensemble']['clean']['r2']:.5f}")

    # Plot CV comparison chart
    fig, ax = plt.subplots(figsize=(9.5, 4.3), dpi=180)
    labels = ["Baseline LGBM\n(Raw, No Time Decomp.)", "Hybrid\nMLP", "Hybrid\nXGBoost", "Hybrid\nLightGBM", "Hybrid\nCatBoost", "Hybrid\nEnsemble"]
    keys = ["baseline_notime_lgb", "mlp", "xgb", "lgb", "cat", "ensemble"]
    fold3_clean = [temporal_results[k][-1]["clean"]["rmse"] for k in keys]
    mean_clean = [np.mean([f["clean"]["rmse"] for f in temporal_results[k]]) for k in keys]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, mean_clean, width=w, label="3-Fold Expanding Temporal Mean Clean RMSE", color="#455A60")
    b2 = ax.bar(x + w / 2, fold3_clean, width=w, label="Fold 3 (Sep-Oct Holdout) Clean RMSE", color="#064A56")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Clean Holdout RMSE ($)")
    ax.set_title("Validation Performance: Temporal Decomposition & Ensemble vs. Baseline", fontsize=12, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"${h:.1f}", ha="center", va="bottom", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "cv_comparison.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "ensemble_weights": weights,
        "temporal_folds": temporal_results,
        "unseen_city_validation": unseen_results,
    }
    (REPORTS_DIR / "cv_metrics.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved metrics to reports/cv_metrics.json and plots to reports/.")


if __name__ == "__main__":
    main()

