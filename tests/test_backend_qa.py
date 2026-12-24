"""Comprehensive backend QA tests for validation, error handling, history, alerts, and readiness."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from api.service import ShelfAnalysisService


class _FakeDetector:
    device = "cpu"

    def predict(
        self,
        photo,
        conf_threshold: float,
        iou_threshold: float,
        max_det: int | None,
        low_stock_threshold: int,
        zone_count: int,
        zone_low_stock_threshold: int,
        empty_gap_ratio: float,
        uncertain_conf_low: float,
        uncertain_conf_high: float,
    ) -> dict:
        return {
            "backend": "yolo",
            "model_version": "test_full_yolo11s",
            "image_width": 640,
            "image_height": 480,
            "latency_ms": 11.4,
            "total_count": 4,
            "counts_by_category": {"object": 4},
            "low_stock_threshold": low_stock_threshold,
            "is_low_stock": 4 < low_stock_threshold,
            "stock_status": "low" if 4 < low_stock_threshold else "ok",
            "flagged_zones": ["Left"] if 4 < low_stock_threshold else [],
            "zones": [
                {
                    "zone_index": 0,
                    "zone_name": "Left",
                    "x_start": 0.0,
                    "x_end": 213.3,
                    "count": 1,
                    "is_low_stock": True,
                    "has_empty_gap": False,
                    "max_gap_ratio": 0.1,
                },
                {
                    "zone_index": 1,
                    "zone_name": "Center",
                    "x_start": 213.3,
                    "x_end": 426.6,
                    "count": 2,
                    "is_low_stock": False,
                    "has_empty_gap": False,
                    "max_gap_ratio": 0.08,
                },
                {
                    "zone_index": 2,
                    "zone_name": "Right",
                    "x_start": 426.6,
                    "x_end": 640.0,
                    "count": 1,
                    "is_low_stock": False,
                    "has_empty_gap": False,
                    "max_gap_ratio": 0.05,
                },
            ],
            "confidence_stats": {
                "mean": 0.78,
                "min": 0.65,
                "max": 0.92,
                "uncertain_count": 0,
                "uncertain_share": 0.0,
            },
            "detections": [
                {
                    "x1": 10.0,
                    "y1": 20.0,
                    "x2": 50.0,
                    "y2": 80.0,
                    "confidence": 0.88,
                    "class_id": 0,
                    "label": "object",
                }
            ],
        }


def _make_jpeg_bytes(width: int = 128, height: int = 96) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(140, 155, 170)).save(buf, format="JPEG")
    return buf.getvalue()


def _make_test_client(tmp_path: Path, detector=_FakeDetector()) -> TestClient:
    svc = ShelfAnalysisService(
        detector=detector,
        monitoring_log_path=tmp_path / "monitoring.jsonl",
        review_queue_path=tmp_path / "review.jsonl",
        feedback_log_path=tmp_path / "feedback.jsonl",
        history_log_path=tmp_path / "history.jsonl",
        history_images_dir=tmp_path / "history_images",
    )
    return TestClient(create_app(service=svc))


def test_ready_and_model_info_endpoints(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    ready_res = client.get("/ready")
    assert ready_res.status_code == 200
    assert ready_res.json()["model_loaded"] is True

    info_res = client.get("/model-info")
    assert info_res.status_code == 200
    payload = info_res.json()
    assert "active_model" in payload
    assert "registry" in payload
    assert "evaluations" in payload

    unloaded_svc = ShelfAnalysisService(
        detector=None,
        monitoring_log_path=tmp_path / "m2.jsonl",
        history_log_path=tmp_path / "h2.jsonl",
        history_images_dir=tmp_path / "hi2",
    )
    unloaded_svc.detector = None
    unloaded_svc.load_error = "Forced unavailable for readiness test"
    degraded_client = TestClient(create_app(service=unloaded_svc))
    not_ready = degraded_client.get("/ready")
    assert not_ready.status_code == 503


def test_predict_validation_errors(tmp_path: Path, monkeypatch) -> None:
    client = _make_test_client(tmp_path)

    empty_res = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert empty_res.status_code == 400
    assert empty_res.json()["error_code"] == "empty_upload"

    bad_ext = client.post("/predict", files={"file": ("notes.txt", b"not-an-image", "text/plain")})
    assert bad_ext.status_code == 415
    assert bad_ext.json()["error_code"] == "unsupported_media_type"

    corrupt = client.post("/predict", files={"file": ("broken.jpg", b"not-jpeg-bytes", "image/jpeg")})
    assert corrupt.status_code == 400
    assert corrupt.json()["error_code"] == "invalid_image"

    tiny_buf = BytesIO()
    Image.new("RGB", (8, 8)).save(tiny_buf, format="JPEG")
    too_small = client.post("/predict", files={"file": ("tiny.jpg", tiny_buf.getvalue(), "image/jpeg")})
    assert too_small.status_code == 400

    invalid_param = client.post(
        "/predict",
        files={"file": ("ok.jpg", _make_jpeg_bytes(), "image/jpeg")},
        data={"conf_threshold": "1.75", "iou_threshold": "0.40", "zone_count": "3"},
    )
    assert invalid_param.status_code == 422

    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    oversize_svc = ShelfAnalysisService(
        detector=_FakeDetector(),
        monitoring_log_path=tmp_path / "m3.jsonl",
        history_log_path=tmp_path / "h3.jsonl",
        history_images_dir=tmp_path / "hi3",
    )
    oversize_client = TestClient(create_app(service=oversize_svc))
    too_big = oversize_client.post(
        "/predict",
        files={"file": ("huge.jpg", b"\xff" * (2 * 1024 * 1024), "image/jpeg")},
    )
    assert too_big.status_code == 413
    assert too_big.json()["error_code"] == "payload_too_large"


def test_history_alerts_and_cors_roundtrip(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    pred = client.post(
        "/predict",
        files={"file": ("shelf_a.jpg", _make_jpeg_bytes(), "image/jpeg")},
        data={"low_stock_threshold": "20", "conf_threshold": "0.20", "iou_threshold": "0.40", "zone_count": "3"},
        headers={"Origin": "http://localhost:8000"},
    )
    assert pred.status_code == 200
    assert "access-control-allow-origin" in pred.headers
    event_id = pred.json()["event_id"]
    assert event_id

    hist = client.get("/history")
    assert hist.status_code == 200
    items = hist.json()["items"]
    assert len(items) == 1
    assert items[0]["event_id"] == event_id

    detail = client.get(f"/history/{event_id}")
    assert detail.status_code == 200
    assert detail.json()["filename"] == "shelf_a.jpg"

    img_res = client.get(f"/history/{event_id}/image")
    assert img_res.status_code == 200
    assert img_res.headers["content-type"].startswith("image/")

    alerts = client.get("/alerts")
    assert alerts.status_code == 200
    alert_list = alerts.json()["alerts"]
    assert len(alert_list) >= 1
    assert any(a["zone_name"] == "Left" for a in alert_list)

    missing_detail = client.get("/history/does-not-exist")
    assert missing_detail.status_code == 404


def test_full_dataset_checkpoint_live_inference(tmp_path: Path) -> None:
    """Verify actual full-dataset best.pt loads and runs end-to-end when present locally."""
    import pytest

    weights = Path("models/full_dataset/best.pt")
    sample = Path("data/processed/images/test/test_000_00000.jpg")
    if not weights.exists() or not sample.exists():
        pytest.skip("Full-dataset checkpoint or local sample photo not present")

    svc = ShelfAnalysisService(
        config_path=Path("configs/inference.yaml"),
        monitoring_log_path=tmp_path / "m_full.jsonl",
        review_queue_path=tmp_path / "r_full.jsonl",
        feedback_log_path=tmp_path / "f_full.jsonl",
        history_log_path=tmp_path / "h_full.jsonl",
        history_images_dir=tmp_path / "hi_full",
    )
    client = TestClient(create_app(service=svc))
    info = client.get("/model-info").json()
    assert info["active_model"]["model_version"] == "full_yolo11s_960"
    assert info["active_model"]["max_det"] == 718

    res = client.post(
        "/predict",
        files={"file": (sample.name, sample.read_bytes(), "image/jpeg")},
        data={"low_stock_threshold": "10", "zone_count": "3"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model_version"] == "full_yolo11s_960"
    assert body["total_count"] > 0
    assert len(body["zones"]) == 3
    assert len(body["detections"]) == body["total_count"]

