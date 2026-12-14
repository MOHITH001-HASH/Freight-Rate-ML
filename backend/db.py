from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "app_data" / "freight.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS training_runs (
                run_id TEXT PRIMARY KEY,
                trained_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                filter_outliers INTEGER NOT NULL,
                n_train_raw INTEGER NOT NULL,
                n_train_fit INTEGER NOT NULL,
                outliers_filtered INTEGER NOT NULL,
                duration_sec REAL NOT NULL,
                holdout_clean_rmse REAL,
                holdout_clean_mae REAL,
                holdout_clean_r2 REAL,
                holdout_all_rmse REAL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                pickup TEXT NOT NULL,
                delivery TEXT NOT NULL,
                distance REAL NOT NULL,
                equipment TEXT NOT NULL,
                weight REAL NOT NULL,
                load_date TEXT NOT NULL,
                market_index REAL NOT NULL,
                predicted_rate REAL NOT NULL,
                rate_per_mile REAL NOT NULL,
                run_id TEXT,
                breakdown_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_training_run(meta: dict[str, Any]) -> None:
    hm = meta.get("holdout_metrics") or {}
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO training_runs (
                run_id, trained_at, mode, filter_outliers,
                n_train_raw, n_train_fit, outliers_filtered, duration_sec,
                holdout_clean_rmse, holdout_clean_mae, holdout_clean_r2, holdout_all_rmse,
                metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta["run_id"],
                meta["trained_at"],
                meta["mode"],
                1 if meta["filter_outliers"] else 0,
                int(meta["n_train_raw"]),
                int(meta["n_train_fit"]),
                int(meta["outliers_filtered"]),
                float(meta["duration_sec"]),
                hm.get("clean_rmse"),
                hm.get("clean_mae"),
                hm.get("clean_r2"),
                hm.get("all_rmse"),
                json.dumps(meta),
            ),
        )
        conn.commit()


def list_training_runs(limit: int = 20) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM training_runs ORDER BY trained_at DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["metadata"] = json.loads(item.pop("metadata_json"))
        item["filter_outliers"] = bool(item["filter_outliers"])
        out.append(item)
    return out


def save_prediction_log(entry: dict[str, Any]) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_history (
                created_at, pickup, delivery, distance, equipment,
                weight, load_date, market_index, predicted_rate, rate_per_mile,
                run_id, breakdown_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry["created_at"],
                entry["pickup"],
                entry["delivery"],
                float(entry["distance"]),
                entry["equipment"],
                float(entry["weight"]),
                entry["load_date"],
                float(entry["market_index"]),
                float(entry["predicted_rate"]),
                float(entry["rate_per_mile"]),
                entry.get("run_id"),
                json.dumps(entry.get("breakdown", {})),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_prediction_history(limit: int = 30) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM prediction_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["breakdown"] = json.loads(item.pop("breakdown_json"))
        out.append(item)
    return out


def delete_prediction_log(pred_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM prediction_history WHERE id = ?", (pred_id,))
        conn.commit()
        return cur.rowcount > 0
