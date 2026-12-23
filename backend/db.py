from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "app_data" / "freight.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA temp_store=MEMORY")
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
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS drift_audits (
                audit_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                model_run_id TEXT,
                n_rows INTEGER NOT NULL,
                clean_rmse REAL,
                clean_mae REAL,
                clean_bias REAL,
                audit_json TEXT NOT NULL,
                expert_name TEXT,
                reason_tags_json TEXT,
                expert_notes TEXT,
                recommended_window_months INTEGER,
                retrain_run_id TEXT,
                retrain_summary_json TEXT,
                supporting_docs_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS training_jobs (
                job_id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER NOT NULL,
                message TEXT NOT NULL,
                result_json TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_trained_at ON training_runs(trained_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pred_created_at ON prediction_history(created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audits_created_at ON drift_audits(created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON training_jobs(status, updated_at DESC)")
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


def save_drift_audit(
    audit_id: str,
    created_at: str,
    filename: str,
    model_run_id: str | None,
    audit_payload: dict[str, Any],
) -> None:
    ov = audit_payload["overall"]
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO drift_audits (
                audit_id, created_at, filename, model_run_id,
                n_rows, clean_rmse, clean_mae, clean_bias, audit_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                audit_id,
                created_at,
                filename,
                model_run_id,
                int(ov["n_rows"]),
                ov.get("clean_rmse"),
                ov.get("clean_mae"),
                ov.get("clean_bias"),
                json.dumps(audit_payload),
            ),
        )
        conn.commit()


def update_audit_expert_report(
    audit_id: str,
    expert_name: str,
    reason_tags: list[str],
    expert_notes: str,
    recommended_window_months: int,
) -> bool:
    with get_conn() as conn:
        cur = conn.execute(
            """
            UPDATE drift_audits
            SET expert_name = ?, reason_tags_json = ?, expert_notes = ?, recommended_window_months = ?
            WHERE audit_id = ?
            """,
            (
                expert_name,
                json.dumps(reason_tags),
                expert_notes,
                int(recommended_window_months),
                audit_id,
            ),
        )
        conn.commit()
        return cur.rowcount > 0


def update_audit_retrain_result(
    audit_id: str,
    retrain_run_id: str,
    retrain_summary: dict[str, Any],
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE drift_audits
            SET retrain_run_id = ?, retrain_summary_json = ?
            WHERE audit_id = ?
            """,
            (retrain_run_id, json.dumps(retrain_summary), audit_id),
        )
        conn.commit()


def get_drift_audit(audit_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM drift_audits WHERE audit_id = ?", (audit_id,)).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["audit"] = json.loads(item.pop("audit_json"))
    item["reason_tags"] = json.loads(item.pop("reason_tags_json") or "[]")
    rs = item.pop("retrain_summary_json")
    item["retrain_summary"] = json.loads(rs) if rs else None
    item["supporting_docs"] = json.loads(item.pop("supporting_docs_json", None) or "[]")
    return item


def list_drift_audits(limit: int = 20) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM drift_audits ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["audit"] = json.loads(item.pop("audit_json"))
        item["reason_tags"] = json.loads(item.pop("reason_tags_json") or "[]")
        rs = item.pop("retrain_summary_json")
        item["retrain_summary"] = json.loads(rs) if rs else None
        item["supporting_docs"] = json.loads(item.pop("supporting_docs_json", None) or "[]")
        out.append(item)
    return out

def add_audit_supporting_docs(audit_id: str, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    with get_conn() as conn:
        try:
            conn.execute("ALTER TABLE drift_audits ADD COLUMN supporting_docs_json TEXT")
        except sqlite3.OperationalError:
            pass
        row = conn.execute("SELECT supporting_docs_json FROM drift_audits WHERE audit_id = ?", (audit_id,)).fetchone()
        if row is None:
            raise ValueError(f"Audit ID not found: {audit_id}")
        existing = json.loads(row["supporting_docs_json"] or "[]")
        merged = existing + docs
        conn.execute(
            "UPDATE drift_audits SET supporting_docs_json = ? WHERE audit_id = ?",
            (json.dumps(merged), audit_id),
        )
        conn.commit()
    return merged


def upsert_job(job: dict[str, Any]) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    created_at = job.get("created_at") or now_iso
    result_val = job.get("result")
    result_json = json.dumps(result_val) if result_val is not None else None
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO training_jobs (
                job_id, job_type, status, progress, message,
                result_json, error, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(job["job_id"]),
                str(job.get("job_type", "train")),
                str(job["status"]),
                int(job.get("progress", 0)),
                str(job.get("message", "")),
                result_json,
                job.get("error"),
                created_at,
                now_iso,
            ),
        )
        conn.commit()


def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    rj = item.pop("result_json", None)
    item["result"] = json.loads(rj) if rj else None
    return item


def get_job(job_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)).fetchone()
    return _row_to_job(row) if row is not None else None


def get_active_job() -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM training_jobs WHERE status IN ('queued', 'running') ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
    return _row_to_job(row) if row is not None else None


def mark_stale_jobs_interrupted() -> int:
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.execute(
            """
            UPDATE training_jobs
            SET status = 'interrupted',
                error = 'Server restarted before training job completed.',
                updated_at = ?
            WHERE status IN ('queued', 'running')
            """,
            (now_iso,),
        )
        conn.commit()
        return cur.rowcount