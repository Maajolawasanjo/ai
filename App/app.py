"""
YOLO Vision - live camera detection in your browser.

    pip install ultralytics flask
    python app.py                      # uses MODEL_PATH below
    python app.py path/to/model.pt     # or pass the model path directly

Then open http://localhost:8000
"""
import logging
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from ultralytics import YOLO

# ------------------------------- CONFIG -------------------------------
MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "best.pt"   # <-- your model here
IMG_SIZE = 640        # inference size (use the size you trained with; smaller = faster)
DEVICE = None         # None = auto (NVIDIA GPU -> Apple GPU -> CPU), or "cpu", "cuda:0", "mps"
HOST, PORT = "127.0.0.1", 8000
# ----------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent


def pick_device():
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if DEVICE is None:
    DEVICE = pick_device()

print(f"Loading {MODEL_PATH} on {DEVICE} ...")
model = YOLO(MODEL_PATH)
names = model.names                    # {0: "class_a", 1: "class_b", ...}
model_lock = threading.Lock()          # one inference at a time

# Warm-up, so the first real frame isn't slow
model.predict(np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8), imgsz=IMG_SIZE, device=DEVICE, verbose=False)

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)   # don't print a line per frame


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/api/info")
def info():
    return jsonify(model=Path(MODEL_PATH).name, classes=len(names), imgsz=IMG_SIZE, device=str(DEVICE))


@app.post("/api/detect")
def detect():
    conf = min(max(request.args.get("conf", 0.4, type=float), 0.01), 1.0)
    frame = cv2.imdecode(np.frombuffer(request.get_data(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error="could not decode image"), 400

    t0 = time.perf_counter()
    with model_lock:
        result = model.predict(frame, conf=conf, imgsz=IMG_SIZE, device=DEVICE, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000

    detections = []
    if result.boxes is not None:
        boxes = result.boxes.xyxyn.tolist()      # normalised 0-1 coordinates
        scores = result.boxes.conf.tolist()
        classes = result.boxes.cls.tolist()
        for box, score, cls in zip(boxes, scores, classes):
            cls = int(cls)
            detections.append({
                "cls": cls,
                "name": names[cls],
                "conf": round(score, 3),
                "box": [round(v, 4) for v in box],
            })
    return jsonify(detections=detections, ms=round(ms, 1))


if __name__ == "__main__":
    print(f"\nReady -> open http://localhost:{PORT}\n")
    app.run(host=HOST, port=PORT, threaded=True)