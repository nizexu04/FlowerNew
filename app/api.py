"""FastAPI service entry for flower image recognition."""

import os

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.inference import Predictor
from app.schemas import HealthResponse, PredictResponse, TopKItem

app = FastAPI(title="Flower Recognition API", version="0.1.0")
predictor = Predictor()
DEFAULT_THRESHOLD = 0.45


def _load_threshold() -> float:
    raw = os.getenv("FLOWER_CONF_THRESHOLD", str(DEFAULT_THRESHOLD))
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_THRESHOLD
    return min(max(value, 0.0), 1.0)


@app.get("/")
def index() -> dict:
    """Return service metadata and quick links."""
    return {
        "name": "Flower Recognition API",
        "version": "0.1.0",
        "confidence_threshold": _load_threshold(),
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint used by UI and deployment probes."""
    return HealthResponse(status="ok", model_ready=predictor.model_ready)


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    """Run model inference on an uploaded image file."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are supported.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = predictor.predict_bytes(image_bytes=image_bytes, topk=3)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    threshold = _load_threshold()
    is_confident = result["confidence"] >= threshold
    predicted_class = result["predicted_class"] if is_confident else "unknown"
    predicted_display_name = result["predicted_display_name"] if is_confident else "unknown"
    predicted_display_name_zh = result["predicted_display_name_zh"] if is_confident else "无法确定"

    return PredictResponse(
        predicted_class=predicted_class,
        predicted_display_name=predicted_display_name,
        predicted_display_name_zh=predicted_display_name_zh,
        confidence=result["confidence"],
        is_confident=is_confident,
        threshold=threshold,
        topk=[TopKItem(**item) for item in result["topk"]],
    )
