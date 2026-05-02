"""
main.py
=======
FastAPI server for the Student Performance Prediction API.

Endpoints:
    GET  /                              — health check
    GET  /api/v1/status                 — model status
    POST /api/v1/predict/batch          — predict for all students
    POST /api/v1/predict/{student_id}   — predict for one student
    GET  /api/v1/results                — model comparison results

Run:
    python -m main

IMPORTANT: batch route must be defined BEFORE the {student_id} route
to avoid FastAPI matching "batch" as a student_id integer.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from config import (
    API_HOST, API_PORT, API_PREFIX,
    SAVED_MODELS_DIR, RESULTS_DIR,
    DATABASE_URL,
)
from pipeline.data_loader import load_student_for_prediction
from pipeline.preprocessor import (
    prepare_single_student,
    risk_to_traffic_light,
    student_message,
    risk_label,
)


# ─── Global model store ───────────────────────────────────────────────────────
MODELS = {}


def load_all_models():
    """Load all trained models and scalers into memory at startup."""
    print("[API] Loading trained models...")
    try:
        from models import rf_model, svm_model, lstm_model, bilstm_model

        MODELS["rf_clf"],  MODELS["rf_reg"]  = rf_model.load()
        MODELS["svm_clf"], MODELS["svm_reg"] = svm_model.load()
        MODELS["lstm"]                        = lstm_model.load()
        MODELS["bilstm"]                      = bilstm_model.load()

        MODELS["static_scaler"] = joblib.load(
            os.path.join(SAVED_MODELS_DIR, "static_scaler.pkl"))
        MODELS["seq_scaler"] = joblib.load(
            os.path.join(SAVED_MODELS_DIR, "seq_scaler.pkl"))
        MODELS["encoders"] = joblib.load(
            os.path.join(SAVED_MODELS_DIR, "encoders.pkl"))

        best_path = os.path.join(SAVED_MODELS_DIR, "best_model.json")
        with open(best_path) as f:
            MODELS["best_model_info"] = json.load(f)

        best_name = MODELS["best_model_info"]["model"]
        print(f"[API] All models loaded. Best model: {best_name}")

    except FileNotFoundError as e:
        print(f"[API] WARNING: {e}")
        print("[API] Run 'python -m pipeline.trainer' first.")


# ─── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_all_models()
    yield
    MODELS.clear()
    print("[API] Models unloaded.")


# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="LMS Analytics — Student Performance Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Core prediction logic ────────────────────────────────────────────────────

def _predict_student(student_id: int, model_name: str = None) -> dict:
    """Run prediction for a single student and return structured result."""
    if not MODELS:
        raise HTTPException(status_code=503,
                            detail="Models not loaded. Run trainer.py first.")

    try:
        data = load_student_for_prediction(student_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    student_row  = data["student"].iloc[0]
    cgpa_records = data["cgpa"]

    if cgpa_records.empty:
        raise HTTPException(
            status_code=422,
            detail=f"No CGPA records for student {student_id}. Enter grades first."
        )

    features = prepare_single_student(
        student_row=student_row,
        cgpa_records=cgpa_records,
        static_scaler=MODELS["static_scaler"],
        seq_scaler=MODELS["seq_scaler"],
        encoders=MODELS["encoders"],
    )

    best_name = model_name or MODELS["best_model_info"]["model"]

    if best_name == "Random Forest":
        from models.rf_model import predict as _predict
        result = _predict(features["X_static"], MODELS["rf_clf"], MODELS["rf_reg"])
    elif best_name == "SVM":
        from models.svm_model import predict as _predict
        result = _predict(features["X_static"], MODELS["svm_clf"], MODELS["svm_reg"])
    elif best_name == "LSTM":
        from models.lstm_model import predict as _predict
        result = _predict(features["X_seq"], MODELS["lstm"])
    elif best_name == "BiLSTM":
        from models.bilstm_model import predict as _predict
        result = _predict(features["X_seq"], MODELS["bilstm"])
    else:
        raise HTTPException(status_code=400, detail=f"Unknown model: {best_name}")

    # Work out next semester
    cgpa_sorted = cgpa_records.sort_values(["academic_year", "semester"])
    last        = cgpa_sorted.iloc[-1]
    last_year   = last["academic_year"]
    last_sem    = int(last["semester"])
    last_level  = int(last["level"])

    if last_sem == 1:
        next_year, next_sem = last_year, 2
    else:
        yr = int(last_year.split("/")[0]) + 1
        next_year, next_sem = f"{yr}/{yr + 1}", 1

    next_level = min(400, last_level + (100 if last_sem == 2 else 0))

    return {
        "student_id":                  student_id,
        "predicted_for_academic_year": next_year,
        "predicted_for_semester":      next_sem,
        "predicted_for_level":         next_level,
        "predicted_gpa":               result["predicted_gpa"],
        "risk_level":                  result["risk_label"],
        "confidence_score":            result["confidence"],
        "traffic_light":               risk_to_traffic_light(result["risk_int"]),
        "student_message":             student_message(result["risk_int"]),
        "model_used":                  best_name,
        "semesters_of_data_used":      len(cgpa_records),
        "generated_at":                datetime.now().isoformat(),
    }


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "LMS Analytics — Student Performance Prediction API",
        "version": "1.0.0",
        "status":  "running",
        "docs":    "http://localhost:8001/docs",
    }


@app.get(f"{API_PREFIX}/status")
def status():
    if not MODELS:
        return {"status": "not_ready", "message": "Models not loaded."}
    best = MODELS.get("best_model_info", {})
    return {
        "status":        "ready",
        "best_model":    best.get("model"),
        "f1_score":      best.get("f1"),
        "auc_roc":       best.get("auc"),
        "models_loaded": ["Random Forest", "SVM", "LSTM", "BiLSTM"],
    }


# ─── IMPORTANT: /batch must come BEFORE /{student_id} ────────────────────────
# FastAPI matches routes in order — if {student_id} comes first,
# it will try to parse "batch" as an integer and return a 422 error.

@app.post(f"{API_PREFIX}/predict/batch")
def predict_batch(model: str = None):
    """
    Generate predictions for ALL active students in the database.
    Called by Laravel: POST http://localhost:8001/api/v1/predict/batch
    """
    if not MODELS:
        raise HTTPException(status_code=503, detail="Models not loaded.")

    from sqlalchemy import create_engine, text
    engine = create_engine(DATABASE_URL)

    with engine.connect() as conn:
        student_ids = pd.read_sql(
            text("SELECT id FROM student_profiles WHERE status = 'active'"),
            conn
        )["id"].tolist()

    print(f"[API] Batch prediction for {len(student_ids)} active students...")

    predictions = []
    errors      = []

    for sid in student_ids:
        try:
            pred = _predict_student(int(sid), model)
            predictions.append(pred)
        except HTTPException as e:
            errors.append({"student_id": int(sid), "error": e.detail})
        except Exception as e:
            errors.append({"student_id": int(sid), "error": str(e)})

    print(f"[API] Batch done: {len(predictions)} predictions, {len(errors)} errors")

    return {
        "total":       len(predictions),
        "predictions": predictions,
        "errors":      errors,
    }


@app.post(f"{API_PREFIX}/predict/{{student_id}}")
def predict_student(student_id: int, model: str = None):
    """
    Predict for a single student.
    Called by Laravel: POST http://localhost:8001/api/v1/predict/42
    """
    return _predict_student(student_id, model)


@app.get(f"{API_PREFIX}/results")
def get_results():
    """Return model comparison results from last training run."""
    csv_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404,
                            detail="No results found. Run trainer.py first.")
    df = pd.read_csv(csv_path)
    return {
        "results":    df.to_dict(orient="records"),
        "best_model": MODELS.get("best_model_info", {}),
    }


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=False)