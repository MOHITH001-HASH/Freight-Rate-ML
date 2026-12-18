from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
REPORTS_DIR = ROOT / "reports"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from continuous_learning import (
    audit_actuals_dataframe,
    retrain_with_sliding_window,
)
from db import (
    init_db,
    save_drift_audit,
    save_training_run,
    update_audit_expert_report,
    update_audit_retrain_result,
)
from model_service import BUNDLE_PATH, load_bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit new labeled actuals, trim rolling month window, and retrain the freight rate model."
    )
    parser.add_argument(
        "--actuals",
        required=True,
        help="Path to new labeled CSV containing posted_rate and load features.",
    )
    parser.add_argument(
        "--window-months",
        type=int,
        default=10,
        help="Rolling window length in months (e.g. 10 or 12; use 0 for all history). Default: 10.",
    )
    parser.add_argument(
        "--mode",
        choices=["eco", "fast", "full"],
        default="full",
        help="Training mode: eco (<512MiB LightGBM), fast (1-seed LGB/CAT/XGB), full (2-seed 8-model ensemble). Default: full.",
    )
    parser.add_argument(
        "--no-filter-outliers",
        action="store_true",
        help="Disable 0.65x-1.65x target outlier filtering during training.",
    )
    parser.add_argument(
        "--expert-name",
        default="CLI Operator",
        help="Name of the reviewer logging domain shift reasons.",
    )
    parser.add_argument(
        "--reasons",
        nargs="*",
        default=[],
        help="Domain cause tags (e.g. --reasons 'Fuel Surcharge Shift' 'Holiday Surge').",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Free-text explanation of market or operational changes.",
    )
    parser.add_argument(
        "--eval-test",
        default=None,
        help="Optional labeled test CSV (e.g. data/test.csv) to evaluate the retrained model on after training.",
    )
    parser.add_argument(
        "--no-auto-promote",
        action="store_true",
        help="Keep existing Champion bundle if Challenger RMSE regresses by >5%%.",
    )
    args = parser.parse_args()

    actuals_path = Path(args.actuals).resolve()
    if not actuals_path.is_file():
        raise SystemExit(f"ERROR: Actuals CSV not found: {actuals_path}")

    init_db()
    audit_id = "aud_" + str(uuid.uuid4())[:8]
    new_df = pd.read_csv(actuals_path)

    if BUNDLE_PATH.is_file():
        print(f"[1/4] Auditing {actuals_path.name} ({len(new_df):,} rows) against active Champion model...")
        bundle = load_bundle()
        audit_payload = audit_actuals_dataframe(bundle, new_df)
        ov = audit_payload["overall"]
        print(
            f"      Clean RMSE: ${ov['clean_rmse']:.2f} | Clean MAE: ${ov['clean_mae']:.2f} | "
            f"Bias: ${ov['clean_bias']:+.2f} | Outliers: {ov['n_outliers']}"
        )
        for d in audit_payload["diagnostics"]:
            print(f"      - {d}")

        save_drift_audit(
            audit_id=audit_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            filename=actuals_path.name,
            model_run_id=bundle["metadata"]["run_id"],
            audit_payload=audit_payload,
        )
        update_audit_expert_report(
            audit_id=audit_id,
            expert_name=args.expert_name,
            reason_tags=args.reasons,
            expert_notes=args.notes,
            recommended_window_months=args.window_months,
        )
    else:
        print("[1/4] No existing bundle found; skipping Champion drift audit.")

    print(f"[2/4] Merging with rolling master dataset (window={args.window_months or 'ALL'} months, mode={args.mode})...")
    result = retrain_with_sliding_window(
        pending_csv_path=actuals_path,
        window_months=args.window_months,
        mode=args.mode,
        filter_outliers=not args.no_filter_outliers,
        auto_promote=not args.no_auto_promote,
        progress_cb=lambda pct, msg: print(f"      [{pct:3d}%] {msg}"),
    )

    meta = result["challenger_metadata"]
    save_training_run(meta)
    if BUNDLE_PATH.is_file():
        update_audit_retrain_result(audit_id, meta["run_id"], result)

    wi = result["window_info"]
    hm = meta.get("holdout_metrics") or {}
    print("\n[3/4] Sliding-Window Summary:")
    print(f"      Kept months   : {', '.join(wi['kept_months'])} ({wi['rows_kept']:,} rows)")
    print(f"      Trimmed months: {', '.join(wi['dropped_months']) or 'None'} ({wi['rows_dropped']:,} rows)")
    print(f"      Champion RMSE : ${result['champion_metrics'].get('clean_rmse', 'N/A')}")
    print(f"      Challenger RMSE: ${hm.get('clean_rmse', 'N/A')} (R2={hm.get('clean_r2', 'N/A')})")
    print(f"      Promoted Live : {result['promoted']}")

    if args.eval_test:
        test_path = Path(args.eval_test).resolve()
        if not test_path.is_file():
            raise SystemExit(f"ERROR: Test CSV not found: {test_path}")
        test_df = pd.read_csv(test_path)
        new_bundle = load_bundle()
        test_eval = audit_actuals_dataframe(new_bundle, test_df)
        tov = test_eval["overall"]
        print(
            f"\n[Eval on {test_path.name}] Clean RMSE: ${tov['clean_rmse']:.2f} | "
            f"Clean MAE: ${tov['clean_mae']:.2f} | MAPE: {tov['clean_mape_pct']:.2f}% | "
            f"R2: {tov['clean_r2']:.5f} | Bias: ${tov['clean_bias']:+.2f}"
        )
        result["test_eval"] = test_eval

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_out = REPORTS_DIR / f"retrain_summary_{meta['run_id']}.json"
    summary_out.write_text(json.dumps(result, indent=2))
    print(f"\n[4/4] Saved updated model to {BUNDLE_PATH} and summary to {summary_out}")
    print("      Next: run 'git add models/ensemble_bundle.joblib && git commit -m \"Retrain model\" && git push origin master' to deploy.")


if __name__ == "__main__":
    main()