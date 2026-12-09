"""Unit tests for PlantVillage label parsing, low-confidence guard, and remedies."""

import io

import numpy as np
import pytest
from PIL import Image

from app.services.classifier import (
    _parse_model_config,
    _preprocess_image_array,
    _softmax,
    build_classification_result,
    classify_leaf_image,
    parse_plant_village_label,
)
from app.services.remedies import get_remedy_for_prediction


def _make_png_bytes(color: tuple[int, int, int] = (46, 139, 87)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_parse_plant_village_label_handles_triple_and_single_delimiters() -> None:
    assert parse_plant_village_label("Tomato___Early_blight") == ("Tomato", "Early Blight")
    assert parse_plant_village_label("Tomato___healthy") == ("Tomato", "Healthy")
    assert parse_plant_village_label("Corn_(maize)___Northern_Leaf_Blight") == (
        "Corn (Maize)",
        "Northern Leaf Blight",
    )
    assert parse_plant_village_label("Apple_Apple_scab") == ("Apple", "Apple Scab")
    assert parse_plant_village_label("Tomato with Late Blight") == ("Tomato", "Late Blight")
    assert parse_plant_village_label("Healthy Tomato Plant") == ("Tomato", "Healthy")
    assert parse_plant_village_label("Healthy Apple") == ("Apple", "Healthy")
    assert parse_plant_village_label("Cedar Apple Rust") == ("Apple", "Cedar Apple Rust")
    assert parse_plant_village_label("Tomato Yellow Leaf Curl Virus") == (
        "Tomato",
        "Yellow Leaf Curl Virus",
    )


def test_parse_convnext_config_and_temperature_scaled_softmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = {
        "classes": ["Apple___Apple_scab", "Tomato___healthy"],
        "img_size": 224,
        "temperature": 0.8288,
        "threshold": 0.7530,
        "onnx_int8": {
            "file": "model_int8.onnx",
            "temperature": 0.8375558853149414,
            "threshold": 0.747735857963562,
        },
    }
    parsed = _parse_model_config(cfg)
    assert parsed["id2label"] == {0: "Apple___Apple_scab", 1: "Tomato___healthy"}
    assert parsed["input_size"] == 224
    assert parsed["resize_edge"] == 256
    assert parsed["temperature"] == pytest.approx(0.8375558853149414)
    assert "threshold" not in parsed

    logits = np.array([2.0, 0.5], dtype=np.float32)
    unscaled = _softmax(logits, temperature=1.0)
    calibrated = _softmax(logits, temperature=parsed["temperature"])
    assert calibrated[0] > unscaled[0]

    tensor = _preprocess_image_array(
        _make_png_bytes(),
        input_size=parsed["input_size"],
        resize_edge=parsed["resize_edge"],
        mean=parsed["mean"],
        std=parsed["std"],
        input_shape=["batch_size", 3, 224, 224],
    )
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32

    class _FakeSession:
        def run(self, _outputs: object, _inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            # softmax([0.75, 0.0], temp=1.0) -> ~0.679 (above 0.60, below 0.75)
            return [np.array([[0.75, 0.0]], dtype=np.float32)]

    from app.services import classifier

    fake_bundle = classifier._LoadedModelBundle(
        session=_FakeSession(),  # type: ignore[arg-type]
        id2label={0: "Apple___Apple_scab", 1: "Tomato___healthy"},
        input_name="pixel_values",
        input_shape=["batch_size", 3, 224, 224],
        input_size=224,
        resize_edge=256,
        mean=parsed["mean"],
        std=parsed["std"],
        temperature=1.0,
    )
    monkeypatch.setattr(classifier, "_load_model_bundle", lambda: fake_bundle)

    res = classify_leaf_image(_make_png_bytes(), filename="apple.png", mock_ml=False)
    assert res.confidence == pytest.approx(0.6792, abs=1e-3)
    assert res.status == "diseased"
    assert res.is_low_confidence is False


def test_classify_healthy_mock_image() -> None:
    result = classify_leaf_image(_make_png_bytes(), filename="tomato_healthy.png", mock_ml=True)
    assert result.status == "healthy"
    assert result.is_low_confidence is False
    assert result.confidence == pytest.approx(0.96)
    assert result.plant_name == "Tomato"
    assert result.disease_name == "Healthy"
    assert len(result.top_predictions) == 3
    assert result.remedy.is_retake_guidance is False
    assert len(result.remedy.steps) == 4


def test_classify_diseased_mock_image() -> None:
    result = classify_leaf_image(_make_png_bytes(), filename="tomato_spot.png", mock_ml=True)
    assert result.status == "diseased"
    assert result.is_low_confidence is False
    assert result.confidence == pytest.approx(0.93)
    assert result.plant_name == "Tomato"
    assert result.disease_name == "Early Blight"
    assert result.remedy.is_retake_guidance is False
    assert len(result.remedy.steps) == 4


def test_low_confidence_guard_blocks_treatment_and_returns_retake_guidance() -> None:
    result = classify_leaf_image(_make_png_bytes(), filename="low_blur.png", mock_ml=True)
    assert result.status == "uncertain"
    assert result.is_low_confidence is True
    assert result.confidence == pytest.approx(0.42)
    assert result.remedy.is_retake_guidance is True
    assert "60%" in result.remedy.summary
    assert len(result.remedy.steps) == 4


def test_threshold_boundary_classification() -> None:
    below = build_classification_result(
        [("Tomato___Early_blight", 0.599), ("Tomato___healthy", 0.401)],
        threshold=0.60,
    )
    assert below.status == "uncertain"
    assert below.is_low_confidence is True
    assert below.remedy.is_retake_guidance is True

    at_threshold = build_classification_result(
        [("Tomato___Early_blight", 0.60), ("Tomato___healthy", 0.40)],
        threshold=0.60,
    )
    assert at_threshold.status == "diseased"
    assert at_threshold.is_low_confidence is False
    assert at_threshold.remedy.is_retake_guidance is False


def test_remedy_keyword_mapping_and_invalid_image_rejection() -> None:
    mildew_remedy = get_remedy_for_prediction(
        raw_label="Squash___Powdery_mildew",
        plant_name="Squash",
        disease_name="Powdery Mildew",
        confidence=0.88,
        threshold=0.60,
    )
    assert mildew_remedy.is_retake_guidance is False
    assert "Squash" in mildew_remedy.summary
    assert len(mildew_remedy.steps) == 4

    with pytest.raises(ValueError, match="Invalid or corrupted image"):
        classify_leaf_image(b"not-an-image", filename="broken.jpg", mock_ml=True)
