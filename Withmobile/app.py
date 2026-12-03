"""
YOLO Vision - live camera detection in your browser (desktop or phone).

    pip install ultralytics flask
    python app.py                    # desktop -> http://localhost:8000
    python app.py best.pt --lan      # phone   -> prints an https:// address and a QR code

--lan also needs:  pip install cryptography qrcode
"""
import argparse
import json
import logging
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from ultralytics import YOLO

# ------------------------------- CONFIG -------------------------------
MODEL_PATH = "best.pt"   # <-- your model here (or pass it on the command line)
IMG_SIZE = 640           # inference size (use the size you trained with; smaller = faster)
DEVICE = None            # None = auto (NVIDIA GPU -> Apple GPU -> CPU), or "cpu", "cuda:0", "mps"
# ----------------------------------------------------------------------

parser = argparse.ArgumentParser(description="YOLO Vision - live camera detection")
parser.add_argument("model", nargs="?", default=MODEL_PATH, help="path to your .pt model")
parser.add_argument("--lan", action="store_true", help="serve HTTPS on your network so a phone can connect")
args = parser.parse_args()

MODEL_PATH = args.model
PORT = 8443 if args.lan else 8000
BASE_DIR = Path(__file__).resolve().parent


def pick_device():
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))     # nothing is sent; this just picks the right network interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def show_qr(url):
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.print_ascii(invert=True)
    except Exception:
        pass                                  # the QR code is optional: just type the URL instead


def make_icon(size=512):
    """Home-screen icon, drawn here so you don't need any image files."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    t = ((x + y) / (2 * size))[..., None]
    purple = np.array([255, 92, 124], np.float32)          # BGR
    cyan = np.array([238, 211, 34], np.float32)
    img = (purple * (1 - t) + cyan * t).astype(np.uint8)
    m, arm, th, white = int(size * 0.24), int(size * 0.17), int(size * 0.045), (255, 255, 255)
    for sx in (1, -1):
        for sy in (1, -1):
            cx = m if sx == 1 else size - m
            cy = m if sy == 1 else size - m
            cv2.line(img, (cx, cy), (cx + sx * arm, cy), white, th, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + sy * arm), white, th, cv2.LINE_AA)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.11), white, th, cv2.LINE_AA)
    return cv2.imencode(".png", img)[1].tobytes()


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

ICON = make_icon()
MANIFEST = json.dumps({
    "name": "YOLO Vision", "short_name": "YOLO Vision", "start_url": "/", "display": "standalone",
    "background_color": "#0a0c11", "theme_color": "#0a0c11",
    "icons": [{"src": "/icon.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}],
})


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/manifest.webmanifest")
def manifest():
    return app.response_class(MANIFEST, mimetype="application/manifest+json")


@app.get("/icon.png")
def icon():
    return app.response_class(ICON, mimetype="image/png")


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
    if args.lan:
        url = f"https://{lan_ip()}:{PORT}"
        print(f"\nOn your phone (same Wi-Fi) open:  {url}\n")
        show_qr(url)
        print("\nYour browser will warn about the certificate (it's self-signed). "
              "That's expected: tap Advanced -> Proceed.\n")
        app.run(host="0.0.0.0", port=PORT, threaded=True, ssl_context="adhoc")
    else:
        print(f"\nReady -> open http://localhost:{PORT}\n")
        app.run(host="127.0.0.1", port=PORT, threaded=True)