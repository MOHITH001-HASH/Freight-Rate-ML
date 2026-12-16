from __future__ import annotations

import io
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FRONTEND_DIST = ROOT / "frontend" / "dist"
SCORER_DIR = ROOT / "scorer_results"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from db import (
    delete_prediction_log,
    init_db,
    list_prediction_history,
    list_training_runs,
    save_prediction_log,
    save_training_run,
)
from features import haversine_miles
from model_service import (
    BUNDLE_PATH,
    _estimate_daily_mi,
    compute_eda_payload,
    load_bundle,
    predict_dataframe,
    train_and_save_bundle,
)

app = FastAPI(title="Freight Rate Intelligence API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATE: dict[str, Any] = {
    "bundle": None,
    "eda": None,
    "jobs": {},
    "lock": threading.Lock(),
}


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
    mode: str = Field(default="fast", pattern="^(fast|full)$")
    filter_outliers: bool = True
    holdout_start: str = "2025-09-01"
    weights: dict[str, float] | None = None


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
    if BUNDLE_PATH.is_file():
        bundle = load_bundle()
        _STATE["bundle"] = bundle
        existing = list_training_runs(limit=1)
        if not existing:
            save_training_run(bundle["metadata"])
    else:
        job_id = "startup_" + str(uuid.uuid4())[:6]
        _STATE["jobs"][job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "message": "Auto-training initial fast bundle...",
            "result": None,
            "error": None,
        }
        t = threading.Thread(
            target=_run_training_job,
            args=(job_id, TrainRequest(mode="fast", filter_outliers=True)),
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
    unseen = set(bundle.get("unseen_val_cities", []))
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
    city_coords = bundle["city_coords"]
    if req.pickup not in city_coords:
        raise HTTPException(status_code=400, detail=f"Unknown pickup city: {req.pickup}")
    if req.delivery not in city_coords:
        raise HTTPException(status_code=400, detail=f"Unknown delivery city: {req.delivery}")
    if req.equipment not in {"Dry Van", "Flatbed", "Reefer"}:
        raise HTTPException(status_code=400, detail=f"Unsupported equipment: {req.equipment}")

    p_lat, p_lon = city_coords[req.pickup]
    d_lat, d_lon = city_coords[req.delivery]
    hav = float(haversine_miles(np.array([p_lat]), np.array([p_lon]), np.array([d_lat]), np.array([d_lon]))[0])
    dist = float(req.distance) if req.distance is not None else max(round(hav * 1.1822, 1), 70.0)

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
        "date": req.date,
    }
    if req.market_index is not None:
        row["market_index"] = req.market_index
    else:
        row["market_index"] = _estimate_daily_mi(
            pd.Timestamp(req.date), bundle["daily_mi_dict"], bundle["metadata"]["mi_median"]
        )

    res = predict_dataframe(bundle, pd.DataFrame([row]), include_breakdown=True)
    pred_rate = float(res["predicted_rate"][0])
    rpm = float(res["rate_per_mile"][0])
    eff_mi = float(res["effective_market_index"][0])
    clean_w = float(res["cleaned_weight"][0])
    neg_repaired = bool(res["weight_was_negative"][0] > 0)

    breakdown = {
        "temporal_component_rpm": float(res["temporal_component_rpm"][0]),
        "spatial_load_component_rpm": float(res["spatial_load_component_rpm"][0]),
        "per_model_rates": {k: float(v[0]) for k, v in res["per_model_preds"].items()},
        "haversine_miles": round(hav, 1),
        "circuity_ratio": round(dist / max(hav, 1.0), 3),
        "weight_sign_repaired": neg_repaired,
        "cleaned_weight": clean_w,
        "unseen_city_involved": (
            req.pickup in set(bundle.get("unseen_val_cities", []))
            or req.delivery in set(bundle.get("unseen_val_cities", []))
        ),
    }

    log_id = save_prediction_log(
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pickup": req.pickup,
            "delivery": req.delivery,
            "distance": dist,
            "equipment": req.equipment,
            "weight": clean_w,
            "load_date": req.date,
            "market_index": eff_mi,
            "predicted_rate": pred_rate,
            "rate_per_mile": rpm,
            "run_id": bundle["metadata"]["run_id"],
            "breakdown": breakdown,
        }
    )

    return {
        "id": log_id,
        "predicted_rate": pred_rate,
        "rate_per_mile": rpm,
        "distance": dist,
        "effective_market_index": round(eff_mi, 4),
        "breakdown": breakdown,
        "run_id": bundle["metadata"]["run_id"],
    }


@app.post("/api/predict/range")
def predict_range(req: RangeForecastRequest) -> dict[str, Any]:
    bundle = _require_bundle()
    city_coords = bundle["city_coords"]
    if req.pickup not in city_coords or req.delivery not in city_coords:
        raise HTTPException(status_code=400, detail="Unknown pickup or delivery city.")

    dates = pd.date_range(req.start_date, req.end_date, freq="D")
    if len(dates) == 0 or len(dates) > 120:
        raise HTTPException(status_code=400, detail="Date range must be between 1 and 120 days.")

    p_lat, p_lon = city_coords[req.pickup]
    d_lat, d_lon = city_coords[req.delivery]
    hav = float(haversine_miles(np.array([p_lat]), np.array([p_lon]), np.array([d_lat]), np.array([d_lon]))[0])
    dist = float(req.distance) if req.distance is not None else max(round(hav * 1.1822, 1), 70.0)

    rows = []
    for dt in dates:
        mi = _estimate_daily_mi(dt, bundle["daily_mi_dict"], bundle["metadata"]["mi_median"])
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
                "weight": abs(req.weight),
                "date": dt.strftime("%Y-%m-%d"),
                "market_index": mi,
            }
        )

    df = pd.DataFrame(rows)
    res = predict_dataframe(bundle, df, include_breakdown=True)
    series = [
        {
            "date": rows[i]["date"],
            "dow": pd.Timestamp(rows[i]["date"]).strftime("%a"),
            "predicted_rate": float(res["predicted_rate"][i]),
            "rate_per_mile": float(res["rate_per_mile"][i]),
            "market_index": round(float(res["effective_market_index"][i]), 4),
        }
        for i in range(len(rows))
    ]
    return {
        "lane": f"{req.pickup} -> {req.delivery}",
        "distance": dist,
        "equipment": req.equipment,
        "weight": abs(req.weight),
        "series": series,
        "summary": {
            "min": round(float(np.min(res["predicted_rate"])), 2),
            "mean": round(float(np.mean(res["predicted_rate"])), 2),
            "max": round(float(np.max(res["predicted_rate"])), 2),
        },
    }


@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...)) -> StreamingResponse:
    bundle = _require_bundle()
    raw_bytes = await file.read()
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


@app.post("/api/predict/score-validation")
def score_builtin_validation() -> dict[str, Any]:
    bundle = _require_bundle()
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


@app.get("/api/predictions/history")
async def get_prediction_history() -> dict[str, Any]:
    return {"items": list_prediction_history(limit=40)}


@app.delete("/api/predictions/history/{pred_id}")
def remove_prediction_history(pred_id: int) -> dict[str, bool]:
    deleted = delete_prediction_log(pred_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Quote not found")
    return {"deleted": True}


def _run_training_job(job_id: str, req: TrainRequest, train_csv_path: Path | None = None) -> None:
    def progress_cb(pct: int, msg: str) -> None:
        with _STATE["lock"]:
            _STATE["jobs"][job_id]["progress"] = pct
            _STATE["jobs"][job_id]["message"] = msg

    try:
        with _STATE["lock"]:
            _STATE["jobs"][job_id]["status"] = "running"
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
    except Exception as exc:
        with _STATE["lock"]:
            _STATE["jobs"][job_id]["status"] = "failed"
            _STATE["jobs"][job_id]["error"] = str(exc)


@app.post("/api/train")
def start_training(req: TrainRequest) -> dict[str, str]:
    with _STATE["lock"]:
        for jid, job in _STATE["jobs"].items():
            if job.get("status") in {"queued", "running"}:
                raise HTTPException(status_code=409, detail=f"Training job {jid} is already running.")
        job_id = str(uuid.uuid4())[:8]
        _STATE["jobs"][job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "message": "Queued training job...",
            "result": None,
            "error": None,
        }

    thread = threading.Thread(target=_run_training_job, args=(job_id, req), daemon=True)
    thread.start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/train/status/{job_id}")
async def get_training_status(job_id: str) -> dict[str, Any]:
    job = _STATE["jobs"].get(job_id)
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


if SCORER_DIR.is_dir():
    app.mount("/scorer_results", StaticFiles(directory=str(SCORER_DIR)), name="scorer_results")

if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
