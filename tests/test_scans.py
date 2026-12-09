"""Integration tests for LeafGuard FastAPI scan, plant, and timeline endpoints."""

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import settings


def _make_image_bytes(fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(34, 139, 34)).save(buf, format=fmt)
    return buf.getvalue()


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["runtime"] == "onnxruntime-cpu"
    assert payload["mock_ml"] is True
    assert payload["confidence_threshold"] == pytest.approx(0.60)


def test_predict_statuses_and_upload_serving(client: TestClient) -> None:
    diseased_res = client.post(
        "/scans/predict",
        files={"file": ("tomato_blight.png", _make_image_bytes(), "image/png")},
        data={"plant_label": "  Tomato Pot 1  ", "notes": "Applied neem spray"},
    )
    assert diseased_res.status_code == 201
    diseased = diseased_res.json()
    assert diseased["plant_label"] == "Tomato Pot 1"
    assert diseased["notes"] == "Applied neem spray"
    assert diseased["status"] == "diseased"
    assert diseased["is_low_confidence"] is False
    assert diseased["remedy"]["is_retake_guidance"] is False
    assert len(diseased["top_predictions"]) == 3

    uploaded_res = client.get(diseased["image_url"])
    assert uploaded_res.status_code == 200

    healthy_res = client.post(
        "/scans/predict",
        files={"file": ("tomato_healthy.png", _make_image_bytes(), "image/png")},
        data={"plant_label": "   "},
    )
    assert healthy_res.status_code == 201
    healthy = healthy_res.json()
    assert healthy["plant_label"] == "Unlabeled Plant"
    assert healthy["status"] == "healthy"
    assert healthy["is_low_confidence"] is False

    low_res = client.post(
        "/scans/predict",
        files={"file": ("low_blur.png", _make_image_bytes(), "image/png")},
        data={"plant_label": "Mystery Fern"},
    )
    assert low_res.status_code == 201
    low = low_res.json()
    assert low["status"] == "uncertain"
    assert low["is_low_confidence"] is True
    assert low["remedy"]["is_retake_guidance"] is True


def test_filtering_patch_and_delete_cleanup(client: TestClient) -> None:
    res1 = client.post(
        "/scans/predict",
        files={"file": ("leaf_blight.png", _make_image_bytes(), "image/png")},
        data={"plant_label": "Balcony Tomato"},
    )
    scan1 = res1.json()

    client.post(
        "/scans/predict",
        files={"file": ("leaf_healthy.png", _make_image_bytes(), "image/png")},
        data={"plant_label": "Kitchen Basil"},
    )

    filtered = client.get("/scans", params={"plant_label": "Balcony Tomato"})
    assert filtered.status_code == 200
    items = filtered.json()
    assert len(items) == 1
    assert items[0]["id"] == scan1["id"]

    status_filtered = client.get("/scans", params={"status": "healthy"})
    assert status_filtered.status_code == 200
    assert len(status_filtered.json()) == 1
    assert status_filtered.json()[0]["plant_label"] == "Kitchen Basil"

    patch_res = client.patch(
        f"/scans/{scan1['id']}",
        json={"plant_label": "Patio Tomato 2", "notes": "Pruned lower stems"},
    )
    assert patch_res.status_code == 200
    patched = patch_res.json()
    assert patched["plant_label"] == "Patio Tomato 2"
    assert patched["notes"] == "Pruned lower stems"

    fetched = client.get(f"/scans/{scan1['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["plant_label"] == "Patio Tomato 2"

    stored_path = Path(settings.UPLOAD_DIR) / scan1["filename"]
    assert stored_path.is_file()

    del_res = client.delete(f"/scans/{scan1['id']}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert not stored_path.exists()

    missing = client.get(f"/scans/{scan1['id']}")
    assert missing.status_code == 404


def test_plants_summary_and_recovery_timeline(client: TestClient) -> None:
    client.post(
        "/scans/predict",
        files={"file": ("day1_blight.png", _make_image_bytes(), "image/png")},
        data={"plant_label": "Tomato Pot 1"},
    )
    client.post(
        "/scans/predict",
        files={"file": ("day7_healthy.png", _make_image_bytes(), "image/png")},
        data={"plant_label": "Tomato Pot 1"},
    )

    plants_res = client.get("/plants")
    assert plants_res.status_code == 200
    plants = plants_res.json()
    assert len(plants) == 1
    assert plants[0]["plant_label"] == "Tomato Pot 1"
    assert plants[0]["scan_count"] == 2
    assert plants[0]["latest_status"] == "healthy"

    timeline_res = client.get("/plants/Tomato Pot 1/timeline")
    assert timeline_res.status_code == 200
    timeline = timeline_res.json()
    assert timeline["plant_label"] == "Tomato Pot 1"
    assert timeline["scan_count"] == 2
    assert timeline["recovery_trend"] == "improving"
    assert [entry["status"] for entry in timeline["scans"]] == ["diseased", "healthy"]

    missing_timeline = client.get("/plants/Unknown Pot/timeline")
    assert missing_timeline.status_code == 404


def test_invalid_file_and_corrupt_image_rejected_with_400(client: TestClient) -> None:
    bad_type = client.post(
        "/scans/predict",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert bad_type.status_code == 400

    corrupt_img = client.post(
        "/scans/predict",
        files={"file": ("broken.png", b"not-a-valid-png", "image/png")},
    )
    assert corrupt_img.status_code == 400
