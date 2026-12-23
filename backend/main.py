from __future__ import annotations

import hmac
import io
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
APP_DATA_DIR = ROOT / "app_data"
FRONTEND_DIST = ROOT / "frontend" / "dist"
SCORER_DIR = ROOT / "scorer_results"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from continuous_learning import (
    MASTER_CSV_PATH,
    PREV_BUNDLE_PATH,
    audit_actuals_dataframe,
    ensure_master_dataset,
    get_master_summary,
    merge_and_slice_window,
    retrain_with_sliding_window,
)
from db import (
    add_audit_supporting_docs,
    delete_prediction_log,
    get_active_job,
    get_drift_audit,
    get_job,
    init_db,
    list_drift_audits,
    list_prediction_history,
    list_training_runs,
    mark_stale_jobs_interrupted,
    save_drift_audit,
    save_prediction_log,
    save_training_run,
    update_audit_expert_report,
    update_audit_retrain_result,
    upsert_job,
)
from features import haversine_miles
from model_service import (
    BUNDLE_PATH,
    _attach_runtime_cache,
    _estimate_daily_mi,
    compute_eda_payload,
    load_bundle,
    predict_dataframe,
    predict_fast_rows,
    train_and_save_bundle,
)

MAX_CSV_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_DOC_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_TOTAL_DOCS_BYTES = 25 * 1024 * 1024
ALLOWED_DOC_EXTS = {".pdf", ".txt", ".md", ".csv", ".json", ".png", ".jpg", ".jpeg", ".docx"}
AUDIT_ID_RE = re.compile(r"^aud_[a-f0-9]{8}$")
PREDICT_CACHE_MAX = 2048
RANGE_CACHE_MAX = 512
RATE_LIMIT_MAX_REQ = int(os.getenv("RATE_LIMIT_MAX_REQ", "30"))
RATE_LIMIT_WINDOW_SEC = 60.0
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "").strip()
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000,https://freight-rate-ml.onrender.com",
    ).split(",")
    if o.strip()
]

app = FastAPI(title="Freight Rate Intelligence API", version="1.2.0")
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


_STATE: dict[str, Any] = {
    "bundle": None,
    "eda": None,
    "jobs": {},
    "lock": threading.Lock(),
    "score_lock": threading.Lock(),
    "predict_cache": OrderedDict(),
    "range_cache": OrderedDict(),
    "rate_buckets": {},
}


def _clear_inference_caches() -> None:
    _STATE["predict_cache"].clear()
    _STATE["range_cache"].clear()


def _lru_get(cache: OrderedDict, key: tuple[Any, ...]) -> Any | None:
    with _STATE["lock"]:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _lru_set(cache: OrderedDict, key: tuple[Any, ...], val: Any, maxsize: int) -> None:
    with _STATE["lock"]:
        if key in cache:
            cache.move_to_end(key)
        cache[key] = val
        while len(cache) > maxsize:
            cache.popitem(last=False)


def _require_admin_auth(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    if not ADMIN_API_KEY:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, ADMIN_API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key header for administrative endpoint.",
        )


def _check_rate_limit(request: Request, bucket_name: str, limit: int = RATE_LIMIT_MAX_REQ) -> None:
    host = request.client.host if request.client else "unknown"
    key = (bucket_name, host)
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SEC
    with _STATE["lock"]:
        q: deque[float] = _STATE["rate_buckets"].setdefault(key, deque())
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit} requests per 60s) on {bucket_name}. Try again shortly.",
            )
        q.append(now)


def _validate_audit_id(audit_id: str) -> None:
    if not AUDIT_ID_RE.match(audit_id):
        raise HTTPException(status_code=400, detail="Invalid audit_id format.")


async def _read_upload_capped(file: UploadFile, max_bytes: int, allowed_exts: set[str]) -> bytes:
    ext = Path(file.filename or "").suffix.lower()
    if ext and ext not in allowed_exts:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed_exts)}")
    buf = bytearray()
    chunk_size = 1024 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds {max_bytes // (1024 * 1024)} MB safety limit.",
            )
    if not buf:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return bytes(buf)


class PredictRequest(BaseModel):
    pickup: str
    delivery: str
    distance: float | None = Field(default=None, gt=0)
    equipment: str = Field(default="Dry Van")
    weight: float = Field(default=32000.0)
    date: str = Field(default="2025-12-15")
    market_index: float | None = Field(default=None, gt=0)


class RangeForecastRequest(BaseModel):
    pickup: str = "Lexington"
    delivery: str = "Fort Wayne"
    distance: float | None = 360.0
    equipment: str = "Dry Van"
    weight: float = 32000.0
    start_date: str = "2025-12-01"
    end_date: str = "2025-12-31"


class TrainRequest(BaseModel):
    mode: str = Field(default="eco", pattern="^(eco|fast|full)$")
    filter_outliers: bool = True
    holdout_start: str = "2025-09-01"
    weights: dict[str, float] | None = None


class ExpertReportRequest(BaseModel):
    audit_id: str
    expert_name: str = Field(default="Pricing Operations")
    reason_tags: list[str] = Field(default_factory=list)
    expert_notes: str = ""
    recommended_window_months: int = Field(default=10, ge=0, le=60)


class WindowPreviewRequest(BaseModel):
    audit_id: str
    window_months: int = Field(default=10, ge=0, le=60)


class CLRetrainRequest(BaseModel):
    audit_id: str
    window_months: int = Field(default=10, ge=0, le=60)
    mode: str = Field(default="eco", pattern="^(eco|fast|full)$")
    filter_outliers: bool = True
    auto_promote: bool = True


def _require_bundle() -> dict[str, Any]:
    bundle = _STATE.get("bundle")
    if bundle is None:
        if BUNDLE_PATH.is_file():
            bundle = load_bundle()
            _STATE["bundle"] = bundle
        else:
            raise HTTPException(
                status_code=503,
                detail="No trained model bundle loaded yet. Trigger /api/train first.",
            )
    return bundle


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    mark_stale_jobs_interrupted()
    if BUNDLE_PATH.is_file():
        bundle = load_bundle()
        _STATE["bundle"] = bundle
        existing = list_training_runs(limit=1)
        if not existing:
            save_training_run(bundle["metadata"])
    else:
        job_id = "startup_" + str(uuid.uuid4())[:6]
        job_rec = {
            "job_id": job_id,
            "job_type": "startup_eco",
            "status": "queued",
            "progress": 0,
            "message": "Auto-training initial eco bundle...",
            "result": None,
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _STATE["jobs"][job_id] = job_rec
        upsert_job(job_rec)
        t = threading.Thread(
            target=_run_training_job,
            args=(job_id, TrainRequest(mode="eco", filter_outliers=True)),
            daemon=True,
        )
        t.start()


@app.get("/api/health")
async def health() -> dict[str, Any]:
    bundle = _STATE.get("bundle")
    if bundle is None and BUNDLE_PATH.is_file():
        bundle = load_bundle()
        _STATE["bundle"] = bundle
    return {
        "status": "ok",
        "model_loaded": bundle is not None,
        "active_run": bundle["metadata"] if bundle else None,
    }


@app.get("/api/metadata")
def metadata() -> dict[str, Any]:
    bundle = _require_bundle()
    city_coords = bundle["city_coords"]
    unseen = _attach_runtime_cache(bundle)["_rt"]["unseen_set"]
    cities = [
        {
            "name": name,
            "lat": round(coords[0], 5),
            "lon": round(coords[1], 5),
            "is_unseen_validation_city": name in unseen,
        }
        for name, coords in sorted(city_coords.items())
    ]
    return {
        "cities": cities,
        "equipment_types": ["Dry Van", "Flatbed", "Reefer"],
        "daily_mi_dict": bundle["daily_mi_dict"],
        "active_model": bundle["metadata"],
    }


@app.post("/api/predict")
def predict_single(req: PredictRequest) -> dict[str, Any]:
    bundle = _require_bundle()
    rt = _attach_runtime_cache(bundle)["_rt"]
    city_coords = bundle["city_coords"]
    if req.pickup not in city_coords:
        raise HTTPException(status_code=400, detail=f"Unknown pickup city: {req.pickup}")
    if req.delivery not in city_coords:
        raise HTTPException(status_code=400, detail=f"Unknown delivery city: {req.delivery}")
    if req.equipment not in {"Dry Van", "Flatbed", "Reefer"}:
        raise HTTPException(status_code=400, detail=f"Unsupported equipment: {req.equipment}")

    try:
        date_key = date.fromisoformat(req.date[:10]).isoformat()
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISO date: {req.date}")

    p_lat, p_lon = city_coords[req.pickup]
    d_lat, d_lon = city_coords[req.delivery]
    hav = float(haversine_miles(np.array([p_lat]), np.array([p_lon]), np.array([d_lat]), np.array([d_lon]))[0])
    dist = float(req.distance) if req.distance is not None else max(round(hav * 1.1822, 1), 70.0)
    run_id = bundle["metadata"]["run_id"]
    mi_key = round(float(req.market_index), 6) if req.market_index is not None else None
    cache_key = (
        run_id,
        req.pickup,
        req.delivery,
        round(dist, 2),
        req.equipment,
        round(float(req.weight), 2),
        date_key,
        mi_key,
    )

    cached = _lru_get(_STATE["predict_cache"], cache_key)
    if cached is not None:
        pred_rate = cached["predicted_rate"]
        rpm = cached["rate_per_mile"]
        eff_mi = cached["effective_market_index"]
        clean_w = cached["cleaned_weight"]
        breakdown = cached["breakdown"]
    else:
        mi_val = (
            float(req.market_index)
            if req.market_index is not None
            else _estimate_daily_mi(date_key, bundle["daily_mi_dict"], bundle["metadata"]["mi_median"], rt=rt)
        )
        row: dict[str, Any] = {
            "pickup": req.pickup,
            "delivery": req.delivery,
            "pickup_lat": p_lat,
            "pickup_lon": p_lon,
            "delivery_lat": d_lat,
            "delivery_lon": d_lon,
            "distance": dist,
            "equipment": req.equipment,
            "weight": req.weight,
            "date": date_key,
            "market_index": mi_val,
        }
        res = predict_fast_rows(bundle, [row], include_breakdown=True)
        pred_rate = float(res["predicted_rate"][0])
        rpm = float(res["rate_per_mile"][0])
        eff_mi = round(float(res["effective_market_index"][0]), 4)
        clean_w = float(res["cleaned_weight"][0])
        neg_repaired = bool(res["weight_was_negative"][0] > 0)
        unseen_set = rt["unseen_set"]

        breakdown = {
            "temporal_component_rpm": float(res["temporal_component_rpm"][0]),
            "spatial_load_component_rpm": float(res["spatial_load_component_rpm"][0]),
            "per_model_rates": {k: float(v[0]) for k, v in res["per_model_preds"].items()},
            "haversine_miles": round(hav, 1),
            "circuity_ratio": round(dist / max(hav, 1.0), 3),
            "weight_sign_repaired": neg_repaired,
            "cleaned_weight": clean_w,
            "distance_warning": (
                f"Entered distance ({dist} mi) is below the 70-mile dataset floor or straight-line Haversine ({round(hav, 1)} mi)."
                if (dist < 70.0 or dist < hav * 0.9)
                else None
            ),
            "unseen_city_involved": (req.pickup in unseen_set or req.delivery in unseen_set),
        }
        _lru_set(
            _STATE["predict_cache"],
            cache_key,
            {
                "predicted_rate": pred_rate,
                "rate_per_mile": rpm,
                "effective_market_index": eff_mi,
                "cleaned_weight": clean_w,
                "breakdown": breakdown,
            },
            PREDICT_CACHE_MAX,
        )

    log_id = save_prediction_log(
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pickup": req.pickup,
            "delivery": req.delivery,
            "distance": dist,
            "equipment": req.equipment,
            "weight": clean_w,
            "load_date": date_key,
            "market_index": eff_mi,
            "predicted_rate": pred_rate,
            "rate_per_mile": rpm,
            "run_id": run_id,
            "breakdown": breakdown,
        }
    )

    return {
        "id": log_id,
        "predicted_rate": pred_rate,
        "rate_per_mile": rpm,
        "distance": dist,
        "effective_market_index": eff_mi,
        "breakdown": breakdown,
        "run_id": run_id,
    }


@app.post("/api/predict/range")
def predict_range(req: RangeForecastRequest) -> dict[str, Any]:
    bundle = _require_bundle()
    rt = _attach_runtime_cache(bundle)["_rt"]
    city_coords = bundle["city_coords"]
    if req.pickup not in city_coords or req.delivery not in city_coords:
        raise HTTPException(status_code=400, detail="Unknown pickup or delivery city.")

    try:
        start_d = date.fromisoformat(req.start_date[:10])
        end_d = date.fromisoformat(req.end_date[:10])
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid start_date or end_date ISO format.")

    n_days = (end_d - start_d).days + 1
    if n_days < 1 or n_days > 120:
        raise HTTPException(status_code=400, detail="Date range must be between 1 and 120 days.")

    p_lat, p_lon = city_coords[req.pickup]
    d_lat, d_lon = city_coords[req.delivery]
    hav = float(haversine_miles(np.array([p_lat]), np.array([p_lon]), np.array([d_lat]), np.array([d_lon]))[0])
    dist = float(req.distance) if req.distance is not None else max(round(hav * 1.1822, 1), 70.0)
    run_id = bundle["metadata"]["run_id"]
    abs_w = abs(float(req.weight))

    r_key = (run_id, req.pickup, req.delivery, round(dist, 2), req.equipment, round(abs_w, 2), start_d.isoformat(), end_d.isoformat())
    cached = _lru_get(_STATE["range_cache"], r_key)
    if cached is not None:
        return cached

    rows = []
    d_isos = []
    d_dows = []
    daily_mi_dict = bundle["daily_mi_dict"]
    mi_median = bundle["metadata"]["mi_median"]
    for step in range(n_days):
        cur_d = start_d + timedelta(days=step)
        d_iso = cur_d.isoformat()
        d_isos.append(d_iso)
        d_dows.append(cur_d.strftime("%a"))
        mi = _estimate_daily_mi(d_iso, daily_mi_dict, mi_median, rt=rt)
        rows.append(
            {
                "pickup": req.pickup,
                "delivery": req.delivery,
                "pickup_lat": p_lat,
                "pickup_lon": p_lon,
                "delivery_lat": d_lat,
                "delivery_lon": d_lon,
                "distance": dist,
                "equipment": req.equipment,
                "weight": abs_w,
                "date": d_iso,
                "market_index": mi,
            }
        )

    res = predict_fast_rows(bundle, rows, include_breakdown=False)
    series = [
        {
            "date": d_isos[i],
            "dow": d_dows[i],
            "predicted_rate": float(res["predicted_rate"][i]),
            "rate_per_mile": float(res["rate_per_mile"][i]),
            "market_index": round(float(res["effective_market_index"][i]), 4),
        }
        for i in range(n_days)
    ]
    payload = {
        "lane": f"{req.pickup} -> {req.delivery}",
        "distance": dist,
        "equipment": req.equipment,
        "weight": abs_w,
        "series": series,
        "summary": {
            "min": round(float(np.min(res["predicted_rate"])), 2),
            "mean": round(float(np.mean(res["predicted_rate"])), 2),
            "max": round(float(np.max(res["predicted_rate"])), 2),
        },
    }
    _lru_set(_STATE["range_cache"], r_key, payload, RANGE_CACHE_MAX)
    return payload


@app.post("/api/predict/batch")
async def predict_batch(request: Request, file: UploadFile = File(...)) -> StreamingResponse:
    _check_rate_limit(request, "predict_batch", limit=20)
    bundle = _require_bundle()
    raw_bytes = await _read_upload_capped(file, MAX_CSV_UPLOAD_BYTES, {".csv"})
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    required = {"pickup", "delivery", "equipment", "weight", "date"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise HTTPException(status_code=400, detail=f"CSV missing required columns: {sorted(missing_cols)}")

    res = predict_dataframe(bundle, df, include_breakdown=False)
    out = df.copy()
    out["predicted_rate"] = res["predicted_rate"]
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=batch_predictions.csv"},
    )


@app.post("/api/predict/score-validation", dependencies=[Depends(_require_admin_auth)])
def score_builtin_validation(request: Request) -> dict[str, Any]:
    _check_rate_limit(request, "score_validation", limit=10)
    bundle = _require_bundle()
    if not _STATE["score_lock"].acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Validation scoring already in progress. Try again in a few seconds.")
    try:
        val_df = pd.read_csv(DATA_DIR / "validation.csv")
        template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
        dec_df = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")

        val_res = predict_dataframe(bundle, val_df, include_breakdown=False)
        pred_map = pd.Series(val_res["predicted_rate"], index=val_df["load_id"].astype(str))
        out_val = template[["load_id"]].copy()
        out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_map)
        out_val.to_csv(ROOT / "validation_predictions.csv", index=False)

        dec_res = predict_dataframe(bundle, dec_df, include_breakdown=False)
        out_dec = dec_df[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
        out_dec["predicted_rate"] = dec_res["predicted_rate"]
        out_dec.to_csv(DATA_DIR / "december_chart_inputs.csv", index=False)

        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "score.py"),
                "--predictions",
                str(ROOT / "validation_predictions.csv"),
                "--december-predictions",
                str(DATA_DIR / "december_chart_inputs.csv"),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=proc.stderr or proc.stdout)

        return {
            "scorer_output": proc.stdout.strip().splitlines(),
            "validation_stats": {
                "rows": int(len(out_val)),
                "mean": round(float(out_val["predicted_rate"].mean()), 2),
                "median": round(float(out_val["predicted_rate"].median()), 2),
                "min": round(float(out_val["predicted_rate"].min()), 2),
                "max": round(float(out_val["predicted_rate"].max()), 2),
            },
            "december_stats": {
                "rows": int(len(out_dec)),
                "mean": round(float(out_dec["predicted_rate"].mean()), 2),
                "min": round(float(out_dec["predicted_rate"].min()), 2),
                "max": round(float(out_dec["predicted_rate"].max()), 2),
            },
            "chart_url": f"/scorer_results/candidate_december.png?t={int(datetime.now().timestamp())}",
        }
    finally:
        _STATE["score_lock"].release()


@app.get("/api/predictions/history")
async def get_prediction_history() -> dict[str, Any]:
    return {"items": list_prediction_history(limit=40)}


@app.delete("/api/predictions/history/{pred_id}", dependencies=[Depends(_require_admin_auth)])
def remove_prediction_history(pred_id: int) -> dict[str, bool]:
    deleted = delete_prediction_log(pred_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Quote not found")
    return {"deleted": True}


def _run_training_job(job_id: str, req: TrainRequest, train_csv_path: Path | None = None) -> None:
    last_db_pct = {"v": -10}

    def progress_cb(pct: int, msg: str) -> None:
        with _STATE["lock"]:
            job = _STATE["jobs"][job_id]
            job["progress"] = pct
            job["message"] = msg
            snap = dict(job)
        if pct - last_db_pct["v"] >= 10 or pct >= 95:
            last_db_pct["v"] = pct
            upsert_job(snap)

    try:
        with _STATE["lock"]:
            _STATE["jobs"][job_id]["status"] = "running"
            snap = dict(_STATE["jobs"][job_id])
        upsert_job(snap)
        meta = train_and_save_bundle(
            mode=req.mode,
            filter_outliers=req.filter_outliers,
            holdout_start=req.holdout_start,
            custom_weights=req.weights,
            train_csv_path=train_csv_path,
            progress_cb=progress_cb,
        )
        bundle = load_bundle()
        save_training_run(meta)
        with _STATE["lock"]:
            _STATE["bundle"] = bundle
            _STATE["jobs"][job_id]["status"] = "completed"
            _STATE["jobs"][job_id]["progress"] = 100
            _STATE["jobs"][job_id]["result"] = meta
            snap = dict(_STATE["jobs"][job_id])
        _clear_inference_caches()
        upsert_job(snap)
    except Exception as exc:
        with _STATE["lock"]:
            _STATE["jobs"][job_id]["status"] = "failed"
            _STATE["jobs"][job_id]["error"] = str(exc)
            snap = dict(_STATE["jobs"][job_id])
        upsert_job(snap)


@app.post("/api/train", dependencies=[Depends(_require_admin_auth)])
def start_training(request: Request, req: TrainRequest) -> dict[str, str]:
    _check_rate_limit(request, "train", limit=6)
    with _STATE["lock"]:
        for jid, job in _STATE["jobs"].items():
            if job.get("status") in {"queued", "running"}:
                raise HTTPException(status_code=409, detail=f"Training job {jid} is already running.")
        job_id = str(uuid.uuid4())[:8]
        job_rec = {
            "job_id": job_id,
            "job_type": f"train_{req.mode}",
            "status": "queued",
            "progress": 0,
            "message": "Queued training job...",
            "result": None,
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _STATE["jobs"][job_id] = job_rec
    upsert_job(job_rec)

    thread = threading.Thread(target=_run_training_job, args=(job_id, req), daemon=True)
    thread.start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/train/active")
async def get_active_training_job() -> dict[str, Any]:
    for job in _STATE["jobs"].values():
        if job.get("status") in {"queued", "running"}:
            return {"active": True, "job": job}
    db_job = get_active_job()
    if db_job is not None:
        return {"active": True, "job": db_job}
    return {"active": False, "job": None}


@app.get("/api/train/status/{job_id}")
async def get_training_status(job_id: str) -> dict[str, Any]:
    job = _STATE["jobs"].get(job_id) or get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/train/runs")
async def get_training_runs() -> dict[str, Any]:
    return {"runs": list_training_runs(limit=20)}


@app.get("/api/eda/summary")
def get_eda_summary() -> dict[str, Any]:
    if _STATE.get("eda") is None:
        _STATE["eda"] = compute_eda_payload()
    return _STATE["eda"]


@app.get("/api/cl/status")
def cl_status() -> dict[str, Any]:
    return {
        "master_summary": get_master_summary(),
        "can_rollback": PREV_BUNDLE_PATH.is_file(),
        "audits": list_drift_audits(limit=15),
    }


@app.post("/api/cl/audit")
async def cl_audit_upload(request: Request, file: UploadFile | None = File(default=None), demo_sep_oct: bool = False) -> dict[str, Any]:
    _check_rate_limit(request, "cl_audit", limit=15)
    bundle = _require_bundle()
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    audit_id = "aud_" + str(uuid.uuid4())[:8]
    pending_path = APP_DATA_DIR / f"pending_actuals_{audit_id}.csv"

    if demo_sep_oct:
        tr_df = pd.read_csv(DATA_DIR / "train_test.csv")
        sub = tr_df[tr_df["date"] >= "2025-09-01"].copy()
        sub.to_csv(pending_path, index=False)
        filename = "demo_sep_oct_2025_actuals.csv"
    else:
        if file is None:
            raise HTTPException(status_code=400, detail="Provide a labeled CSV file or set demo_sep_oct=true.")
        raw_bytes = await _read_upload_capped(file, MAX_CSV_UPLOAD_BYTES, {".csv"})
        try:
            sub = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")
        sub.to_csv(pending_path, index=False)
        filename = Path(file.filename or "uploaded_actuals.csv").name

    try:
        audit_payload = audit_actuals_dataframe(bundle, sub)
    except Exception as exc:
        pending_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))

    created_at = datetime.now(timezone.utc).isoformat()
    save_drift_audit(
        audit_id=audit_id,
        created_at=created_at,
        filename=filename,
        model_run_id=bundle["metadata"]["run_id"],
        audit_payload=audit_payload,
    )
    return {
        "audit_id": audit_id,
        "filename": filename,
        "created_at": created_at,
        "audit": audit_payload,
    }


@app.get("/api/cl/audit/{audit_id}")
def cl_get_audit(audit_id: str) -> dict[str, Any]:
    _validate_audit_id(audit_id)
    rec = get_drift_audit(audit_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Audit ID not found.")
    pending_path = APP_DATA_DIR / f"pending_actuals_{audit_id}.csv"
    return {
        "audit_id": rec["audit_id"],
        "filename": rec["filename"],
        "created_at": rec["created_at"],
        "audit": rec["audit"],
        "expert_name": rec.get("expert_name"),
        "reason_tags": rec.get("reason_tags") or [],
        "expert_notes": rec.get("expert_notes") or "",
        "recommended_window_months": rec.get("recommended_window_months"),
        "supporting_docs": rec.get("supporting_docs") or [],
        "has_pending_csv": pending_path.is_file(),
    }


@app.post("/api/cl/window-preview")
def cl_window_preview(req: WindowPreviewRequest) -> dict[str, Any]:
    _validate_audit_id(req.audit_id)
    pending_path = APP_DATA_DIR / f"pending_actuals_{req.audit_id}.csv"
    if not pending_path.is_file():
        raise HTTPException(status_code=404, detail="Pending actuals CSV for this audit_id was not found.")
    master_path = ensure_master_dataset()
    master_df = pd.read_csv(master_path, usecols=["date", "load_id", "posted_rate"])
    new_df = pd.read_csv(pending_path, usecols=lambda c: c in {"date", "load_id", "posted_rate"})
    _, info = merge_and_slice_window(master_df, new_df, req.window_months)
    return info


@app.post("/api/cl/expert-report", dependencies=[Depends(_require_admin_auth)])
def cl_save_expert_report(req: ExpertReportRequest) -> dict[str, Any]:
    _validate_audit_id(req.audit_id)
    ok = update_audit_expert_report(
        audit_id=req.audit_id,
        expert_name=req.expert_name,
        reason_tags=req.reason_tags,
        expert_notes=req.expert_notes,
        recommended_window_months=req.recommended_window_months,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Audit ID not found.")
    return {"saved": True, "audit_id": req.audit_id}


def _run_cl_retrain_job(job_id: str, req: CLRetrainRequest, pending_path: Path) -> None:
    last_db_pct = {"v": -10}

    def progress_cb(pct: int, msg: str) -> None:
        with _STATE["lock"]:
            job = _STATE["jobs"][job_id]
            job["progress"] = pct
            job["message"] = msg
            snap = dict(job)
        if pct - last_db_pct["v"] >= 10 or pct >= 95:
            last_db_pct["v"] = pct
            upsert_job(snap)

    try:
        with _STATE["lock"]:
            _STATE["jobs"][job_id]["status"] = "running"
            snap = dict(_STATE["jobs"][job_id])
        upsert_job(snap)
        result = retrain_with_sliding_window(
            pending_csv_path=pending_path,
            window_months=req.window_months,
            mode=req.mode,
            filter_outliers=req.filter_outliers,
            auto_promote=req.auto_promote,
            progress_cb=progress_cb,
        )
        bundle = load_bundle()
        meta = result["challenger_metadata"]
        save_training_run(meta)
        update_audit_retrain_result(req.audit_id, meta["run_id"], result)
        with _STATE["lock"]:
            _STATE["bundle"] = bundle
            _STATE["jobs"][job_id]["status"] = "completed"
            _STATE["jobs"][job_id]["progress"] = 100
            _STATE["jobs"][job_id]["result"] = result
            snap = dict(_STATE["jobs"][job_id])
        _clear_inference_caches()
        upsert_job(snap)
    except Exception as exc:
        with _STATE["lock"]:
            _STATE["jobs"][job_id]["status"] = "failed"
            _STATE["jobs"][job_id]["error"] = str(exc)
            snap = dict(_STATE["jobs"][job_id])
        upsert_job(snap)


@app.post("/api/cl/retrain", dependencies=[Depends(_require_admin_auth)])
def cl_start_retrain(request: Request, req: CLRetrainRequest) -> dict[str, str]:
    _check_rate_limit(request, "cl_retrain", limit=6)
    _validate_audit_id(req.audit_id)
    pending_path = APP_DATA_DIR / f"pending_actuals_{req.audit_id}.csv"
    if not pending_path.is_file():
        raise HTTPException(status_code=404, detail="Pending actuals CSV not found for this audit_id.")

    with _STATE["lock"]:
        for jid, job in _STATE["jobs"].items():
            if job.get("status") in {"queued", "running"}:
                raise HTTPException(status_code=409, detail=f"Training job {jid} is already running.")
        job_id = "cl_" + str(uuid.uuid4())[:6]
        job_rec = {
            "job_id": job_id,
            "job_type": f"cl_{req.mode}",
            "status": "queued",
            "progress": 0,
            "message": "Queued sliding-window retraining...",
            "result": None,
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _STATE["jobs"][job_id] = job_rec
    upsert_job(job_rec)

    thread = threading.Thread(target=_run_cl_retrain_job, args=(job_id, req, pending_path), daemon=True)
    thread.start()
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/cl/rollback", dependencies=[Depends(_require_admin_auth)])
def cl_rollback() -> dict[str, Any]:
    if not PREV_BUNDLE_PATH.is_file():
        raise HTTPException(status_code=404, detail="No previous bundle available for rollback.")
    tmp_bundle = BUNDLE_PATH.with_name(f"{BUNDLE_PATH.name}.tmp")
    shutil.copy2(PREV_BUNDLE_PATH, tmp_bundle)
    os.replace(tmp_bundle, BUNDLE_PATH)
    bundle = load_bundle()
    with _STATE["lock"]:
        _STATE["bundle"] = bundle
    _clear_inference_caches()
    return {"rolled_back": True, "active_run": bundle["metadata"]}


@app.post("/api/cl/reset-master", dependencies=[Depends(_require_admin_auth)])
def cl_reset_master() -> dict[str, Any]:
    tmp_master = MASTER_CSV_PATH.with_name(f"{MASTER_CSV_PATH.name}.tmp")
    shutil.copy2(DATA_DIR / "train_test.csv", tmp_master)
    os.replace(tmp_master, MASTER_CSV_PATH)
    return {"reset": True, "master_summary": get_master_summary()}


@app.post("/api/cl/expert-docs/{audit_id}", dependencies=[Depends(_require_admin_auth)])
async def cl_upload_expert_docs(audit_id: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
    _validate_audit_id(audit_id)
    rec = get_drift_audit(audit_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Audit ID not found.")
    doc_dir = APP_DATA_DIR / "expert_docs" / audit_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    saved_docs = []
    total_bytes = 0
    for f in files:
        safe_name = Path(f.filename or "document.txt").name
        content = await _read_upload_capped(f, MAX_DOC_UPLOAD_BYTES, ALLOWED_DOC_EXTS)
        total_bytes += len(content)
        if total_bytes > MAX_TOTAL_DOCS_BYTES:
            raise HTTPException(status_code=413, detail="Total uploaded expert documents exceed 25 MB limit.")
        target = (doc_dir / safe_name).resolve()
        if target.parent != doc_dir.resolve():
            raise HTTPException(status_code=400, detail="Invalid filename.")
        target.write_bytes(content)
        saved_docs.append({
            "filename": safe_name,
            "size_bytes": len(content),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        })
    all_docs = add_audit_supporting_docs(audit_id, saved_docs)
    return {"audit_id": audit_id, "supporting_docs": all_docs}


@app.get("/api/cl/expert-docs/{audit_id}/{filename}")
def cl_download_expert_doc(audit_id: str, filename: str) -> FileResponse:
    _validate_audit_id(audit_id)
    safe_name = Path(filename).name
    doc_dir = (APP_DATA_DIR / "expert_docs" / audit_id).resolve()
    target = (doc_dir / safe_name).resolve()
    if target.parent != doc_dir or not target.is_file():
        raise HTTPException(status_code=404, detail="Supporting document not found.")
    return FileResponse(str(target), filename=safe_name)


@app.get("/api/cl/report/{audit_id}")
def cl_download_report(audit_id: str) -> PlainTextResponse:
    _validate_audit_id(audit_id)
    rec = get_drift_audit(audit_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Audit record not found.")
    ov = rec["audit"]["overall"]
    lines = [
        f"# Freight Rate Continuous Learning & Drift Post-Mortem ({audit_id})",
        f"- Created At: {rec['created_at']}",
        f"- Uploaded Actuals File: {rec['filename']}",
        f"- Evaluated Champion Model: {rec['model_run_id']}",
        "",
        "## 1. Error Audit on Actuals",
        f"- Rows Evaluated: {ov['n_rows']:,} (Inliers: {ov['n_inliers']:,}, Outliers: {ov['n_outliers']:,})",
        f"- Clean RMSE: ${ov['clean_rmse']:.2f} | Clean MAE: ${ov['clean_mae']:.2f} | Clean R2: {ov['clean_r2']:.5f}",
        f"- Clean Mean Bias (Actual - Predicted): ${ov['clean_bias']:+.2f}",
        f"- All-Row RMSE: ${ov['all_rmse']:.2f}",
        "",
        "## 2. Automated Diagnostics",
    ]
    for d in rec["audit"]["diagnostics"]:
        lines.append(f"- {d}")
    lines += [
        "",
        "## 3. Domain Expert Diagnosis",
        f"- Expert: {rec.get('expert_name') or 'Not provided'}",
        f"- Reason Tags: {', '.join(rec.get('reason_tags') or ['None'])}",
        f"- Recommended Window: {rec.get('recommended_window_months') or 'N/A'} months",
        f"- Notes: {rec.get('expert_notes') or 'N/A'}",
        f"- Supporting Documents: {', '.join([d['filename'] for d in (rec.get('supporting_docs') or [])]) or 'None'}",
    ]
    if rec.get("retrain_summary"):
        rs = rec["retrain_summary"]
        wi = rs["window_info"]
        ch = rs["challenger_metadata"]
        lines += [
            "",
            "## 4. Sliding-Window Retraining Result",
            f"- Window Size: {wi['window_months']} months ({wi['date_range'][0]} to {wi['date_range'][1]})",
            f"- Dropped Old Months: {', '.join(wi['dropped_months']) or 'None'} ({wi['rows_dropped']:,} rows trimmed)",
            f"- Kept Months: {', '.join(wi['kept_months'])} ({wi['rows_kept']:,} rows)",
            f"- New Challenger Run: {ch['run_id']} ({ch['mode'].upper()})",
            f"- Champion Clean RMSE: ${rs['champion_metrics'].get('clean_rmse', 'N/A')}",
            f"- Challenger Clean RMSE: ${ch['holdout_metrics'].get('clean_rmse', 'N/A')}",
            f"- Promoted to Production: {rs['promoted']}",
        ]
    return PlainTextResponse(
        "\n".join(lines),
        headers={"Content-Disposition": f"attachment; filename=drift_report_{audit_id}.md"},
    )


@app.get("/api/cl/export-bundle")
def cl_export_bundle() -> FileResponse:
    if not BUNDLE_PATH.is_file():
        raise HTTPException(status_code=404, detail="Model bundle not found.")
    return FileResponse(
        str(BUNDLE_PATH),
        media_type="application/octet-stream",
        filename="ensemble_bundle.joblib",
    )


if SCORER_DIR.is_dir():
    app.mount("/scorer_results", StaticFiles(directory=str(SCORER_DIR)), name="scorer_results")

if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        dist_root = FRONTEND_DIST.resolve()
        target = (dist_root / full_path).resolve()
        if full_path and str(target).startswith(str(dist_root) + os.sep) and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(FRONTEND_DIST / "index.html"))