from __future__ import annotations

from io import BytesIO

from PIL import Image

from app.inference import Predictor


def _fake_image_bytes() -> bytes:
    image = Image.new("RGB", (224, 224), color=(255, 0, 0))
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


def test_predictor_returns_expected_shape() -> None:
    predictor = Predictor(weights_path="models/does_not_exist.pth")
    result = predictor.predict_bytes(_fake_image_bytes(), topk=3)

    assert "predicted_class" in result
    assert "confidence" in result
    assert "topk" in result
    assert len(result["topk"]) == 3

