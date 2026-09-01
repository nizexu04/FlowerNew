from __future__ import annotations

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.api import app


def _make_image_file() -> bytes:
    image = Image.new("RGB", (128, 128), color=(0, 255, 0))
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


def test_health() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_endpoint() -> None:
    client = TestClient(app)
    img_bytes = _make_image_file()
    files = {"file": ("demo.jpg", img_bytes, "image/jpeg")}
    resp = client.post("/predict", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert "predicted_class" in data
    assert "confidence" in data
    assert len(data["topk"]) > 0

