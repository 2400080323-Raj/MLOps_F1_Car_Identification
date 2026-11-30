"""Inference service: FastAPI + Prometheus metrics + background video-stream worker.

Environment variables
  MODEL_PATH     weights file                         (default weights/best.pt, falls back to yolov8n.pt)
  MODEL_VERSION  label shown in metrics               (default "dev")
  VIDEO_SOURCE   video file / RTSP url to process continuously (empty = worker off)
  LOOP           1 = restart the video when it ends   (default 1)
  CONF, IMGSZ, DEVICE                                  (default 0.25, 416, cpu)
  CLASSES        comma list of class ids to keep, e.g. "2,7" for a COCO model (default: all)

Endpoints
  GET  /health       liveness / readiness
  GET  /metrics      Prometheus metrics
  GET  /latest.jpg   last annotated frame from the stream worker
  POST /predict      upload an image, get detections as JSON
Run:  uvicorn src.serve:app --host 0.0.0.0 --port 8000     (from the project root)
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from ultralytics import YOLO

MODEL_PATH = os.getenv("MODEL_PATH", "weights/best.pt")
MODEL_VERSION = os.getenv("MODEL_VERSION", "dev")
VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", "")
LOOP = os.getenv("LOOP", "1") == "1"
CONF = float(os.getenv("CONF", "0.25"))
IMGSZ = int(os.getenv("IMGSZ", "416"))
DEVICE = os.getenv("DEVICE", "cpu")
CLASSES = [int(c) for c in os.getenv("CLASSES", "").split(",") if c.strip()] or None

if not Path(MODEL_PATH).exists():
    print(f"[serve] {MODEL_PATH} not found, falling back to yolov8n.pt (COCO classes 2,7 = car,truck)")
    MODEL_PATH = "yolov8n.pt"
    CLASSES = CLASSES or [2, 7]

# ---- Prometheus metrics ---------------------------------------------------- #
FRAMES = Counter("f1_frames_processed_total", "Frames processed by the stream worker")
LATENCY = Histogram("f1_inference_latency_seconds", "Per-frame detection+tracking latency",
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0))
FPS = Gauge("f1_fps", "Frames per second of the stream worker (rolling)")
DETS = Histogram("f1_detections_per_frame", "Number of detections per frame",
                 buckets=(0, 1, 2, 3, 4, 6, 8, 12, 20))
MEAN_CONF = Gauge("f1_mean_confidence", "Mean detection confidence of the last frame")
ACTIVE = Gauge("f1_active_tracks", "Tracks visible in the last frame")
UNIQUE = Counter("f1_unique_tracks_total", "Distinct track IDs seen since start")
RUNNING = Gauge("f1_stream_running", "1 while the stream worker is running")
REQS = Counter("f1_predict_requests_total", "Calls to /predict")
INFO = Gauge("f1_model_info", "Loaded model", ["version", "weights"])
INFO.labels(version=MODEL_VERSION, weights=Path(MODEL_PATH).name).set(1)

app = FastAPI(title="F1 Video Analytics")
app.mount("/metrics", make_asgi_app())

_latest_jpg: bytes | None = None
_lock = threading.Lock()
_predict_model: YOLO | None = None


def _get_predict_model() -> YOLO:
    global _predict_model
    if _predict_model is None:
        _predict_model = YOLO(MODEL_PATH)  # separate instance: tracking state must not be shared
    return _predict_model


def stream_worker():
    global _latest_jpg
    model = YOLO(MODEL_PATH)
    seen: set[int] = set()
    window: list[float] = []
    RUNNING.set(1)
    while True:
        cap = cv2.VideoCapture(VIDEO_SOURCE)
        if not cap.isOpened():
            print(f"[serve] cannot open VIDEO_SOURCE={VIDEO_SOURCE}, retrying in 5 s")
            time.sleep(5)
            continue
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            res = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=CONF, imgsz=IMGSZ,
                              classes=CLASSES, device=DEVICE, verbose=False)[0]
            dt = time.perf_counter() - t0

            boxes = res.boxes
            n = len(boxes) if boxes is not None else 0
            FRAMES.inc()
            LATENCY.observe(dt)
            DETS.observe(n)
            window.append(dt)
            window = window[-30:]
            FPS.set(len(window) / max(sum(window), 1e-9))
            if n:
                MEAN_CONF.set(float(boxes.conf.mean()))
            if boxes is not None and boxes.id is not None:
                ids = [int(i) for i in boxes.id.cpu().numpy()]
                ACTIVE.set(len(ids))
                for i in ids:
                    if i not in seen:
                        seen.add(i)
                        UNIQUE.inc()
            else:
                ACTIVE.set(0)

            ok2, buf = cv2.imencode(".jpg", res.plot(), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok2:
                with _lock:
                    _latest_jpg = buf.tobytes()
        cap.release()
        if not LOOP:
            break
        model.predictor = None  # reset tracker state when the clip restarts
        seen.clear()
    RUNNING.set(0)


@app.on_event("startup")
def _startup():
    if VIDEO_SOURCE:
        threading.Thread(target=stream_worker, daemon=True).start()


@app.get("/health")
def health():
    return {"status": "ok", "model": Path(MODEL_PATH).name, "version": MODEL_VERSION,
            "stream": bool(VIDEO_SOURCE)}


@app.get("/latest.jpg")
def latest():
    with _lock:
        data = _latest_jpg
    if data is None:
        raise HTTPException(404, "no frame yet (is VIDEO_SOURCE set?)")
    return Response(content=data, media_type="image/jpeg")


@app.post("/predict")
async def predict(file: Annotated[UploadFile, File()]):
    REQS.inc()
    raw = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image")
    t0 = time.perf_counter()
    res = _get_predict_model().predict(img, conf=CONF, imgsz=IMGSZ, classes=CLASSES, device=DEVICE, verbose=False)[0]
    dt = time.perf_counter() - t0
    dets = [{"box": [round(float(v), 1) for v in b], "confidence": round(float(c), 3)}
            for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]
    return {"count": len(dets), "latency_ms": round(dt * 1000, 1), "detections": dets}
