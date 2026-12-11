# Helmet & Triple-Riding Detection Backend (FastAPI + OpenCV + YOLO11)

Backend inference service and reviewer dashboard for **Helmet & Triple-Riding Detection in Indian Night and Rain Conditions**.

## Architecture
- `app/preprocessing.py` — Lighting inspection (`Day/Clear` vs `Night/Low-Light`) + OpenCV CLAHE contrast enhancement.
- `app/detector.py` — Ultralytics YOLO11 wrapper (detects motorcycles & riders out of the box with `yolo11n.pt`, and supports custom `weights/best.pt` for `helmet`/`no-helmet`).
- `app/association.py` — Spatial rider-to-motorcycle matching + triple-riding (`>= 3` riders) and no-helmet flagging + evidence annotation.
- `app/main.py` — FastAPI REST endpoints (`/`, `/detect`, `/detect-video`, `/violations`) + Swagger `/docs`.

## Run Locally
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000` in your browser for the live demo UI or `http://127.0.0.1:8000/docs` for Swagger API docs.
