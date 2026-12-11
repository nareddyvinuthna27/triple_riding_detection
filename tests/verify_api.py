"""Verification suite for the Capstone FastAPI backend, OpenCV preprocessing, and YOLO11n inference."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import io
import json
from pathlib import Path
import sys

import cv2
from fastapi import UploadFile
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.association import associate_and_check_violations
from app.main import dashboard, detect_image, get_violation_logs


def test_association_filters_pedestrian() -> None:
    """Verify 3 seated riders trigger triple_riding=True while a distant pedestrian is ignored."""
    mock_detections = {
        "motorcycles": [{"bbox": [200, 220, 420, 380], "conf": 0.92}],
        "riders": [
            {"bbox": [220, 120, 290, 320], "conf": 0.90},
            {"bbox": [275, 115, 345, 325], "conf": 0.88},
            {"bbox": [330, 130, 400, 330], "conf": 0.86},
            {"bbox": [20, 100, 80, 340], "conf": 0.95},
        ],
        "helmets": [],
        "no_helmets": [{"bbox": [280, 115, 325, 165], "conf": 0.84}],
    }
    reports = associate_and_check_violations(mock_detections)
    assert len(reports) == 1
    assert reports[0]["rider_count"] == 3
    assert reports[0]["triple_riding"] is True
    assert reports[0]["helmet_violation"] is True
    print("UNIT_TEST_PASSED: Association isolated 3 riders & ignored pedestrian.", flush=True)


def test_fastapi_pipeline() -> None:
    """Exercise GET /, POST /detect, and GET /violations handlers directly with YOLO11n."""
    html = dashboard()
    assert "Helmet & Triple-Riding Detection API" in html
    print("DASHBOARD_HTML_PASSED", flush=True)

    img = np.full((360, 640, 3), 40, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    upload = UploadFile(filename="night_sample.jpg", file=io.BytesIO(enc.tobytes()))

    result = detect_image(upload)
    assert result["condition"] == "Night / Low-Light"
    assert "latency_ms" in result
    ev_file = BASE_DIR / result["evidence_url"].lstrip("/")
    assert ev_file.exists(), f"Evidence file not created: {ev_file}"
    print("DETECT_PIPELINE_PASSED:", json.dumps(result), flush=True)

    logs = get_violation_logs()
    assert len(logs) >= 1
    print(f"VIOLATIONS_LOG_PASSED: {len(logs)} log entry verified.", flush=True)


if __name__ == "__main__":
    test_association_filters_pedestrian()
    test_fastapi_pipeline()
