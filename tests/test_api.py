"""FastAPI endpoint tests covering health, prediction, monitoring, feedback, and web UI."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from api.service import ShelfAnalysisService
from src.data.preprocessing import compute_image_stats, preprocess_photo
from src.models.counting import Detection, summarize_shelf_inventory


class FakeDetector:
    """Deterministic in-memory detector used solely for API contract verification."""

    def predict(
        self,
        photo: Any,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        max_det: int | None = None,
        low_stock_threshold: int = 10,
        zone_count: int = 3,
        zone_low_stock_threshold: int = 3,
        empty_gap_ratio: float = 0.20,
        uncertain_conf_low: float = 0.20,
        uncertain_conf_high: float = 0.45,
    ) -> dict[str, Any]:
        canvas, info = preprocess_photo(photo)
        detections = [
            Detection(x1=20.0, y1=30.0, x2=80.0, y2=130.0, confidence=0.88),
            Detection(x1=120.0, y1=30.0, x2=180.0, y2=130.0, confidence=0.32),
        ]
        summary = summarize_shelf_inventory(
            detections=detections,
            image_width=info["w"],
            low_stock_threshold=low_stock_threshold,
            zone_count=zone_count,
            zone_low_stock_threshold=zone_low_stock_threshold,
            empty_gap_ratio=empty_gap_ratio,
            uncertain_conf_low=uncertain_conf_low,
            uncertain_conf_high=uncertain_conf_high,
        )
        return {
            "backend": "test-fake",
            "model_version": "v0-test",
            "image_width": int(info["w"]),
            "image_height": int(info["h"]),
            "latency_ms": 5.0,
            "image_stats": compute_image_stats(canvas),
            **summary,
        }


def _png_bytes(width: int = 300, height: int = 200) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(180, 180, 180)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_missing_model_behavior(tmp_path: Path) -> None:
    svc = ShelfAnalysisService(
        config_path=Path("configs/inference.yaml"),
        detector=None,
        monitoring_log_path=tmp_path / "events.jsonl",
        review_queue_path=tmp_path / "queue.jsonl",
        feedback_log_path=tmp_path / "feedback.jsonl",
    )
    if svc.detector is None:
        client = TestClient(create_app(service=svc))
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json()["model_loaded"] is False

        pred = client.post("/predict", files={"file": ("shelf.png", _png_bytes(), "image/png")})
        assert pred.status_code == 503


def test_predict_feedback_monitoring_and_web_ui(tmp_path: Path) -> None:
    svc = ShelfAnalysisService(
        config_path=Path("configs/inference.yaml"),
        detector=FakeDetector(),
        monitoring_log_path=tmp_path / "events.jsonl",
        review_queue_path=tmp_path / "queue.jsonl",
        feedback_log_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(create_app(service=svc))

    assert client.get("/").status_code == 200
    assert client.get("/health").json()["model_loaded"] is True

    bad = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert bad.status_code == 400

    res = client.post(
        "/predict",
        files={"file": ("shelf.png", _png_bytes(), "image/png")},
        data={"low_stock_threshold": "5", "conf_threshold": "0.25", "iou_threshold": "0.50"},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["total_count"] == 2
    assert payload["is_low_stock"] is True
    assert payload["queued_for_review"] is True  # 1 of 2 detections (50%) in uncertain range [0.20, 0.45]

    fb = client.post(
        "/feedback",
        json={"event_id": payload["event_id"], "predicted_count": 2, "true_count": 3},
    )
    assert fb.status_code == 200
    assert fb.json()["abs_error"] == 1

    mon = client.get("/monitoring")
    assert mon.status_code == 200
    assert mon.json()["summary"]["total_requests"] == 1
    assert mon.json()["summary"]["live_counting_mae"] == 1.0

    samples_res = client.get("/samples")
    assert samples_res.status_code == 200
    assert "samples" in samples_res.json()
    assert client.get("/samples/does_not_exist.jpg").status_code == 404


def test_zone_low_stock_scales_with_total_threshold(tmp_path: Path) -> None:
    class DenseZoneDetector(FakeDetector):
        def predict(self, photo: Any, **kwargs: Any) -> dict[str, Any]:
            canvas, info = preprocess_photo(photo)
            dets = [Detection(x1=10.0 + z * 100.0 + i * 2.0, y1=20.0, x2=25.0 + z * 100.0 + i * 2.0, y2=80.0, confidence=0.9) for z in range(3) for i in range(5)]
            summary = summarize_shelf_inventory(
                detections=dets,
                image_width=info["w"],
                low_stock_threshold=kwargs["low_stock_threshold"],
                zone_count=kwargs["zone_count"],
                zone_low_stock_threshold=kwargs["zone_low_stock_threshold"],
            )
            return {
                "backend": "test-fake",
                "model_version": "v0-test",
                "image_width": int(info["w"]),
                "image_height": int(info["h"]),
                "latency_ms": 1.0,
                **summary,
            }

    svc = ShelfAnalysisService(
        config_path=Path("configs/inference.yaml"),
        detector=DenseZoneDetector(),
        monitoring_log_path=tmp_path / "events.jsonl",
        review_queue_path=tmp_path / "queue.jsonl",
        feedback_log_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(create_app(service=svc))
    res = client.post(
        "/predict",
        files={"file": ("shelf.png", _png_bytes(300, 200), "image/png")},
        data={"low_stock_threshold": "24", "zone_count": "3"},
    )
    assert res.status_code == 200
    assert all(z["is_low_stock"] is True for z in res.json()["zones"])
