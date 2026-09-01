"""Pydantic schemas for API response models."""

from pydantic import BaseModel


class TopKItem(BaseModel):
    class_name: str
    display_name: str
    display_name_zh: str
    score: float


class PredictResponse(BaseModel):
    predicted_class: str
    predicted_display_name: str
    predicted_display_name_zh: str
    confidence: float
    is_confident: bool
    threshold: float
    topk: list[TopKItem]


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
