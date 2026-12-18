"""FastAPI backend serving the Diabetic Retinopathy screening web app and API."""

import csv
import random
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from onnx_inference import STAGE_NAMES, OnnxRetinaPredictor

PROJECT_DIR = Path(__file__).resolve().parent
ONNX_PATH = PROJECT_DIR / "artifacts" / "resnet18.onnx"
WEIGHTS_PATH = PROJECT_DIR / "artifacts" / "dr_weights.npz"
FULL_TEST_MANIFEST = PROJECT_DIR / "artifacts" / "test_split_20pct.csv"
SAMPLE_TEST_MANIFEST = PROJECT_DIR / "artifacts" / "sample_test_manifest.csv"
FRONTEND_DIR = PROJECT_DIR / "frontend"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

STATE: dict[str, Any] = {}


def load_test_samples() -> list[dict[str, Any]]:
    """Load unseen 20% test split manifest (full locally, curated sample on Vercel)."""
    samples: list[dict[str, Any]] = []
    for manifest in (FULL_TEST_MANIFEST, SAMPLE_TEST_MANIFEST):
        if not manifest.exists():
            continue
        with manifest.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                raw_path = Path(row["image_path"])
                img_path = raw_path if raw_path.is_absolute() else (PROJECT_DIR / raw_path)
                if img_path.exists():
                    samples.append({
                        "id": len(samples),
                        "path": img_path,
                        "filename": img_path.name,
                        "actual_binary": row["actual_binary"],
                        "actual_stage": row["actual_stage"],
                    })
        if samples:
            break
    return samples


def build_guidance(result: dict[str, Any]) -> dict[str, str]:
    """Generate interactive user-friendly interpretation notes for the prediction."""
    if not result["has_dr"]:
        return {
            "risk_level": "Low Risk",
            "headline": "No signs of Diabetic Retinopathy detected in this scan.",
            "summary": (
                "The model classified this retinal scan as healthy (No_DR). "
                "Regular annual eye exams are still recommended for anyone managing diabetes."
            ),
        }

    stage = result["estimated_stage"]
    stage_notes = {
        "Mild": "Early microaneurysms or mild retinal changes were detected.",
        "Moderate": "Moderate vascular changes were detected; clinical follow-up is advised.",
        "Severe": "Significant retinal changes detected; prompt ophthalmologist review is recommended.",
        "Proliferate_DR": "Advanced proliferative features detected; urgent specialist evaluation is advised.",
    }
    return {
        "risk_level": "Attention Recommended",
        "headline": f"Potential Diabetic Retinopathy detected ({stage.replace('_', ' ')}).",
        "summary": stage_notes.get(
            stage,
            "Retinal features associated with Diabetic Retinopathy were detected.",
        ),
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not ONNX_PATH.exists() or not WEIGHTS_PATH.exists():
        raise RuntimeError("ONNX model artifacts not found. Run export_onnx.py first.")

    STATE["predictor"] = OnnxRetinaPredictor(ONNX_PATH, WEIGHTS_PATH)
    STATE["test_samples"] = load_test_samples()
    yield
    STATE.clear()


app = FastAPI(
    title="RetinaScan AI — Diabetic Retinopathy Demo",
    description="Interactive ML screening demo (80/20 split, ONNX runtime, no database).",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    predictor: OnnxRetinaPredictor = STATE["predictor"]
    return {
        "status": "ready",
        "device": "cpu-onnx",
        "train_count": 2929,
        "test_count": len(STATE["test_samples"]),
        "test_accuracy": round(predictor.test_accuracy * 100.0, 2),
        "test_roc_auc": round(predictor.test_roc_auc, 4),
        "stages": STAGE_NAMES,
    }


@app.get("/api/samples")
def list_unseen_samples(
    stage: str = Query("all", description="Filter by stage or 'all'"),
    limit: int = Query(10, ge=1, le=30),
) -> dict[str, Any]:
    samples = STATE["test_samples"]
    filtered = [s for s in samples if stage == "all" or s["actual_stage"] == stage]
    chosen = random.sample(filtered, k=min(limit, len(filtered))) if filtered else []
    return {
        "total_unseen": len(samples),
        "items": [
            {
                "id": s["id"],
                "filename": s["filename"],
                "actual_stage": s["actual_stage"],
                "actual_binary": s["actual_binary"],
                "image_url": f"/api/sample-image/{s['id']}",
            }
            for s in chosen
        ],
    }


@app.get("/api/sample-image/{sample_id}")
def get_sample_image(sample_id: int) -> Response:
    samples = STATE["test_samples"]
    if sample_id < 0 or sample_id >= len(samples):
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return Response(content=samples[sample_id]["path"].read_bytes(), media_type="image/png")


@app.post("/api/predict")
async def predict_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Image exceeds the 15 MB upload limit.")

    start = time.perf_counter()
    try:
        result = STATE["predictor"].predict_bytes(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)
    return {
        **result,
        "filename": file.filename or "uploaded-eye-scan",
        "source": "upload",
        "inference_ms": elapsed_ms,
        "guidance": build_guidance(result),
    }


@app.post("/api/predict-sample/{sample_id}")
def predict_sample(sample_id: int) -> dict[str, Any]:
    samples = STATE["test_samples"]
    if sample_id < 0 or sample_id >= len(samples):
        raise HTTPException(status_code=404, detail="Sample image not found.")

    sample = samples[sample_id]
    start = time.perf_counter()
    result = STATE["predictor"].predict_bytes(sample["path"].read_bytes())
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)

    return {
        **result,
        "sample_id": sample_id,
        "filename": sample["filename"],
        "source": "unseen_20pct_test_split",
        "actual_binary": sample["actual_binary"],
        "actual_stage": sample["actual_stage"],
        "matched_actual": result["diagnosis"] == sample["actual_binary"],
        "inference_ms": elapsed_ms,
        "guidance": build_guidance(result),
    }
