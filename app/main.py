"""FastAPI backend for Helmet & Triple-Riding Violation Detection and Evidence Review."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import uuid

BASE_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".mplconfig"))

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

from .association import annotate_evidence, associate_and_check_violations
from .detector import TrafficDetector
from .preprocessing import preprocess_frame

EVIDENCE_DIR = BASE_DIR / "evidence"
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = EVIDENCE_DIR / "violations_log.json"

app = FastAPI(
    title="Helmet & Triple-Riding Detection Backend",
    description="FastAPI + OpenCV + YOLO backend for automated traffic violation screening.",
    version="1.0.0",
)
app.mount("/evidence", StaticFiles(directory=str(EVIDENCE_DIR)), name="evidence")

detector = TrafficDetector()


def _save_log_entry(entry: dict) -> None:
    logs = []
    if LOG_FILE.exists():
        logs = json.loads(LOG_FILE.read_text(encoding="utf-8"))
    logs.insert(0, entry)
    LOG_FILE.write_text(json.dumps(logs[:100], indent=2), encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    """Serve a lightweight interactive web UI for live viva demonstrations."""
    mode = "Custom Helmet+Triple Model (best.pt)" if detector.using_custom else "YOLO11n Base (Triple-Riding Active; Add weights/best.pt for Helmet)"
    return f"""<!DOCTYPE html>
<html>
<head>
  <title>Traffic Violation Backend Demo</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 900px; margin: 40px auto; background: #0f172a; color: #f8fafc; padding: 0 20px; }}
    .card {{ background: #1e293b; padding: 24px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 20px; }}
    h1 {{ color: #38bdf8; margin-top: 0; }}
    button {{ background: #0ea5e9; color: white; border: none; padding: 10px 20px; border-radius: 6px; cursor: pointer; font-weight: bold; }}
    button:hover {{ background: #0284c7; }}
    pre {{ background: #020617; padding: 14px; border-radius: 8px; overflow-x: auto; color: #a7f3d0; }}
    img {{ max-width: 100%; border-radius: 8px; margin-top: 12px; border: 2px solid #38bdf8; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Helmet & Triple-Riding Detection API</h1>
    <p>Active Model: <b>{mode}</b> | Docs: <a href="/docs" style="color:#38bdf8">/docs (Swagger UI)</a></p>
    <form id="uploadForm">
      <input type="file" id="fileInput" accept="image/*" required />
      <button type="submit">Analyze Traffic Frame</button>
    </form>
  </div>
  <div id="resultCard" class="card" style="display:none;">
    <h3>Detection Result & Evidence</h3>
    <img id="previewImg" src="" />
    <pre id="jsonOut"></pre>
  </div>
  <script>
    document.getElementById('uploadForm').onsubmit = async (e) => {{
      e.preventDefault();
      const fd = new FormData();
      fd.append('file', document.getElementById('fileInput').files[0]);
      const res = await fetch('/detect', {{ method: 'POST', body: fd }});
      const data = await res.json();
      document.getElementById('resultCard').style.display = 'block';
      document.getElementById('jsonOut').textContent = JSON.stringify(data, null, 2);
      if (data.evidence_url) document.getElementById('previewImg').src = data.evidence_url + '?t=' + Date.now();
    }};
  </script>
</body>
</html>"""


@app.post("/detect")
def detect_image(file: UploadFile = File(...)) -> dict:
    """Analyze a single traffic image for motorcycles, riders, and triple/helmet violations."""
    raw_bytes = file.file.read()
    arr = np.frombuffer(raw_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file uploaded.")

    t0 = time.perf_counter()
    processed, condition, brightness = preprocess_frame(frame)
    detections = detector.detect(processed)
    bike_reports = associate_and_check_violations(detections)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    annotated = annotate_evidence(processed, bike_reports, condition)
    ev_name = f"ev_{uuid.uuid4().hex[:8]}.jpg"
    cv2.imwrite(str(EVIDENCE_DIR / ev_name), annotated)

    triple_count = sum(1 for b in bike_reports if b["triple_riding"])
    helmet_count = sum(1 for b in bike_reports if b["helmet_violation"]) if detector.using_custom else None
    helmet_status = "ACTIVE" if detector.using_custom else "REQUIRES_CUSTOM_WEIGHTS (weights/best.pt)"

    record = {
        "event_id": ev_name.replace(".jpg", ""),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "condition": condition,
        "mean_brightness": brightness,
        "motorcycles_detected": len(bike_reports),
        "triple_riding_violations": triple_count,
        "helmet_check_status": helmet_status,
        "helmet_violations": helmet_count,
        "latency_ms": latency_ms,
        "human_review_status": "PENDING_REVIEW" if (triple_count or (helmet_count or 0)) else "CLEAR",
        "evidence_url": f"/evidence/{ev_name}",
        "details": bike_reports,
    }
    _save_log_entry(record)
    return record


@app.post("/detect-video")
def detect_video(file: UploadFile = File(...), sample_every_n_frames: int = 5) -> dict:
    """Process a traffic video clip with frame sampling and temporal confirmation (>= 3 frames)."""
    temp_path = EVIDENCE_DIR / f"tmp_{uuid.uuid4().hex[:8]}.mp4"
    temp_path.write_bytes(file.file.read())

    cap = cv2.VideoCapture(str(temp_path))
    if not cap.isOpened():
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Unable to decode uploaded video.")

    frame_idx = 0
    sampled = 0
    triple_frames = 0
    best_snapshot = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % max(1, sample_every_n_frames) == 0:
            sampled += 1
            processed, condition, _ = preprocess_frame(frame)
            detections = detector.detect(processed)
            reports = associate_and_check_violations(detections)
            if any(r["triple_riding"] for r in reports):
                triple_frames += 1
                if best_snapshot is None:
                    best_snapshot = annotate_evidence(processed, reports, condition)
        frame_idx += 1

    cap.release()
    temp_path.unlink(missing_ok=True)

    confirmed = triple_frames >= 3
    ev_url = None
    if best_snapshot is not None:
        ev_name = f"vid_{uuid.uuid4().hex[:8]}.jpg"
        cv2.imwrite(str(EVIDENCE_DIR / ev_name), best_snapshot)
        ev_url = f"/evidence/{ev_name}"

    return {
        "total_frames_read": frame_idx,
        "frames_analyzed": sampled,
        "triple_riding_frames": triple_frames,
        "temporally_confirmed_violation": confirmed,
        "human_review_status": "PENDING_REVIEW" if confirmed else "NO_CONFIRMED_VIOLATION",
        "evidence_url": ev_url,
    }


@app.get("/violations")
def get_violation_logs() -> list[dict]:
    """Return recent candidate violation events for authorized human review."""
    if not LOG_FILE.exists():
        return []
    return json.loads(LOG_FILE.read_text(encoding="utf-8"))
