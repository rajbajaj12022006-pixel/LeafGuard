"""ONNX Runtime ConvNeXt-Tiny PlantVillage classifier with temperature scaling."""

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.schemas import PredictionItem, RemedyInfo, ScanStatus
from app.services.remedies import get_remedy_for_prediction

_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ClassificationResult:
    """Structured inference result including top-3 candidates and remedy guidance."""

    raw_label: str
    plant_name: str
    disease_name: str
    status: ScanStatus
    confidence: float
    is_low_confidence: bool
    top_predictions: list[PredictionItem]
    remedy: RemedyInfo


@dataclass
class _LoadedModelBundle:
    """In-memory ONNX session and dynamic config metadata."""

    session: ort.InferenceSession
    id2label: dict[int, str]
    input_name: str
    input_shape: list[Any]
    input_size: int
    resize_edge: int
    mean: np.ndarray
    std: np.ndarray
    temperature: float


_MODEL_BUNDLE: _LoadedModelBundle | None = None


def _clean_text(value: str) -> str:
    """Normalize underscores and extra whitespace into readable title case."""
    cleaned = " ".join(value.replace("_", " ").split())
    if not cleaned:
        return "Unknown"
    words: list[str] = []
    for word in cleaned.split(" "):
        if word.startswith("(") and word.endswith(")") and len(word) > 2:
            words.append(f"({word[1:-1].capitalize()})")
        else:
            words.append(word.capitalize())
    return " ".join(words)


_KNOWN_CROPS: tuple[str, ...] = (
    "Bell Pepper",
    "Corn (Maize)",
    "Apple",
    "Blueberry",
    "Cherry",
    "Grape",
    "Orange",
    "Peach",
    "Potato",
    "Raspberry",
    "Soybean",
    "Squash",
    "Strawberry",
    "Tomato",
)


def parse_plant_village_label(raw_label: str) -> tuple[str, str]:
    """Parse PlantVillage (___/_) and human-readable HF labels into (plant, disease)."""
    normalized = " ".join(raw_label.strip().split())
    if "___" in normalized:
        plant_part, disease_part = normalized.split("___", 1)
    elif "_" in normalized:
        plant_part, disease_part = normalized.split("_", 1)
    elif " with " in normalized:
        plant_part, disease_part = normalized.split(" with ", 1)
    elif normalized.lower().startswith("healthy "):
        rest = normalized[len("healthy ") :].strip()
        if rest.lower().endswith(" plant"):
            rest = rest[: -len(" plant")].strip()
        return _clean_text(rest), "Healthy"
    else:
        lowered = normalized.lower()
        if "cedar apple" in lowered:
            return "Apple", normalized
        for crop in _KNOWN_CROPS:
            prefix = f"{crop.lower()} "
            if lowered.startswith(prefix):
                remainder = normalized[len(prefix) :].strip()
                return crop, remainder or normalized
        return normalized, ("Healthy" if "healthy" in lowered else normalized)

    plant_name = _clean_text(plant_part)
    if disease_part.strip().lower() == "healthy":
        disease_name = "Healthy"
    else:
        disease_name = _clean_text(disease_part)
    return plant_name, disease_name


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    safe_temp = temperature if temperature > 0 else 1.0
    scaled = logits.astype(np.float32) / np.float32(safe_temp)
    shifted = scaled - np.max(scaled)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _parse_model_config(config_data: dict[str, Any]) -> dict[str, Any]:
    """Extract classes, input size, calibration parameters, and normalization stats."""
    classes = config_data.get("classes")
    if isinstance(classes, list) and classes:
        id2label = {idx: str(label) for idx, label in enumerate(classes)}
    else:
        raw_id2label = config_data.get("id2label", {})
        id2label = {int(k): str(v) for k, v in raw_id2label.items()}

    if not id2label:
        raise ValueError("Model config.json does not contain 'classes' or 'id2label'.")

    input_size = int(config_data.get("img_size") or config_data.get("input_size") or 224)
    resize_edge = int(input_size / 0.875)

    onnx_int8_cfg = config_data.get("onnx_int8")
    if isinstance(onnx_int8_cfg, dict):
        temperature = float(
            onnx_int8_cfg.get("temperature", config_data.get("temperature", 1.0))
        )
    else:
        temperature = float(config_data.get("temperature", 1.0))

    mean_vals = config_data.get("mean", config_data.get("image_mean", _IMAGENET_MEAN))
    std_vals = config_data.get("std", config_data.get("image_std", _IMAGENET_STD))

    return {
        "id2label": id2label,
        "input_size": input_size,
        "resize_edge": resize_edge,
        "temperature": temperature,
        "mean": np.array(mean_vals, dtype=np.float32).reshape(1, 1, 3),
        "std": np.array(std_vals, dtype=np.float32).reshape(1, 1, 3),
    }


def _ensure_cached_file(cache_dir: Path, filename: str) -> str:
    """Return local cached file path if present, else download from Hugging Face Hub."""
    local_candidate = cache_dir / filename
    if local_candidate.is_file():
        return str(local_candidate)
    return hf_hub_download(
        repo_id=settings.MODEL_REPO,
        filename=filename,
        local_dir=str(cache_dir),
    )


def _load_model_bundle() -> _LoadedModelBundle:
    """Download ONNX weights and config.json once and cache InferenceSession in memory."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is not None:
        return _MODEL_BUNDLE

    cache_dir = Path(settings.MODEL_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)

    config_path = _ensure_cached_file(cache_dir, "config.json")
    model_path = _ensure_cached_file(cache_dir, settings.MODEL_FILENAME)

    with open(config_path, encoding="utf-8") as f:
        config_data = json.load(f)

    parsed = _parse_model_config(config_data)
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]

    _MODEL_BUNDLE = _LoadedModelBundle(
        session=session,
        id2label=parsed["id2label"],
        input_name=model_input.name,
        input_shape=list(model_input.shape),
        input_size=parsed["input_size"],
        resize_edge=parsed["resize_edge"],
        mean=parsed["mean"],
        std=parsed["std"],
        temperature=parsed["temperature"],
    )
    return _MODEL_BUNDLE


def _preprocess_image_array(
    image_bytes: bytes,
    input_size: int,
    resize_edge: int,
    mean: np.ndarray,
    std: np.ndarray,
    input_shape: list[Any] | None = None,
) -> np.ndarray:
    """Apply ConvNeXt-Tiny bicubic aspect-resize, center crop, and ImageNet normalization."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            orig_w, orig_h = rgb.size
            if orig_w <= orig_h:
                new_w = resize_edge
                new_h = max(input_size, int(round(orig_h * (resize_edge / orig_w))))
            else:
                new_h = resize_edge
                new_w = max(input_size, int(round(orig_w * (resize_edge / orig_h))))

            resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
            left = (new_w - input_size) // 2
            top = (new_h - input_size) // 2
            cropped = resized.crop((left, top, left + input_size, top + input_size))
            arr = np.asarray(cropped, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc

    normalized = ((arr - mean) / std).astype(np.float32)

    if input_shape and len(input_shape) == 4 and input_shape[3] == 3 and input_shape[1] != 3:
        return np.expand_dims(normalized, axis=0)
    chw = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def _mock_predictions(filename: str) -> list[tuple[str, float]]:
    """Return deterministic predictions controlled by filename hint for offline tests."""
    lowered = filename.lower()
    if "healthy" in lowered:
        return [
            ("Tomato___healthy", 0.96),
            ("Tomato___Early_blight", 0.03),
            ("Tomato___Septoria_leaf_spot", 0.01),
        ]
    if "low" in lowered:
        return [
            ("Potato___Late_blight", 0.42),
            ("Tomato___Late_blight", 0.33),
            ("Apple___Apple_scab", 0.25),
        ]
    return [
        ("Tomato___Early_blight", 0.93),
        ("Tomato___Late_blight", 0.05),
        ("Tomato___healthy", 0.02),
    ]


def build_classification_result(
    ranked_predictions: list[tuple[str, float]],
    threshold: float,
) -> ClassificationResult:
    """Convert ranked (raw_label, confidence) pairs into a guarded ClassificationResult."""
    if not ranked_predictions:
        raise ValueError("Ranked predictions cannot be empty.")

    top_three: list[PredictionItem] = []
    for raw_label, conf in ranked_predictions[:3]:
        plant_name, disease_name = parse_plant_village_label(raw_label)
        top_three.append(
            PredictionItem(
                raw_label=raw_label,
                plant_name=plant_name,
                disease_name=disease_name,
                confidence=round(float(conf), 4),
            )
        )

    primary = top_three[0]
    is_low_confidence = primary.confidence < threshold

    if is_low_confidence:
        status: ScanStatus = "uncertain"
    elif "healthy" in primary.raw_label.lower():
        status = "healthy"
    else:
        status = "diseased"

    remedy = get_remedy_for_prediction(
        raw_label=primary.raw_label,
        plant_name=primary.plant_name,
        disease_name=primary.disease_name,
        confidence=primary.confidence,
        threshold=threshold,
    )

    return ClassificationResult(
        raw_label=primary.raw_label,
        plant_name=primary.plant_name,
        disease_name=primary.disease_name,
        status=status,
        confidence=primary.confidence,
        is_low_confidence=is_low_confidence,
        top_predictions=top_three,
        remedy=remedy,
    )


def classify_leaf_image(
    image_bytes: bytes,
    filename: str = "leaf.jpg",
    mock_ml: bool | None = None,
    confidence_threshold: float | None = None,
) -> ClassificationResult:
    """Classify a plant leaf image using ONNX Runtime or deterministic mock mode."""
    use_mock = settings.MOCK_ML if mock_ml is None else mock_ml
    threshold = (
        settings.CONFIDENCE_THRESHOLD
        if confidence_threshold is None
        else confidence_threshold
    )

    if use_mock:
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Invalid or corrupted image file.") from exc
        return build_classification_result(_mock_predictions(filename), threshold)

    bundle = _load_model_bundle()

    input_tensor = _preprocess_image_array(
        image_bytes=image_bytes,
        input_size=bundle.input_size,
        resize_edge=bundle.resize_edge,
        mean=bundle.mean,
        std=bundle.std,
        input_shape=bundle.input_shape,
    )
    outputs = bundle.session.run(None, {bundle.input_name: input_tensor})
    logits = np.asarray(outputs[0], dtype=np.float32).squeeze()
    probs = _softmax(logits, temperature=bundle.temperature)

    top_indices = np.argsort(probs)[::-1][:3]
    ranked = [
        (bundle.id2label[int(idx)], float(probs[int(idx)]))
        for idx in top_indices
    ]
    return build_classification_result(ranked, threshold)
