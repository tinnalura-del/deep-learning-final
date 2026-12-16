import base64
import binascii
import logging
import os
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "model" / "recycling_sorter_mobilenetv3_small.pth"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
app.logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

sorter = None
model_loading = False
model_error = None
model_lock = threading.RLock()
model_ready = threading.Event()

def load_model():
    global sorter, model_loading, model_error
    with model_lock:
        if sorter is not None or model_loading:
            return
        model_loading = True
        model_error = None
        model_ready.clear()
    try:
        from inference import RecyclingSorter
        app.logger.info("Loading MobileNetV3-Small recycling model")
        loaded = RecyclingSorter(MODEL_PATH)
        with model_lock:
            sorter = loaded
        app.logger.info("Recycling model ready")
    except Exception as exc:
        with model_lock:
            model_error = str(exc)
        app.logger.exception("Model loading failed")
    finally:
        with model_lock:
            model_loading = False
            model_ready.set()

def start_loader():
    with model_lock:
        should_start = sorter is None and not model_loading
    if should_start:
        threading.Thread(target=load_model, daemon=True, name="model-loader").start()

@app.get("/")
def home():
    start_loader()
    return render_template("index.html")

@app.get("/health")
def health():
    start_loader()
    with model_lock:
        return jsonify({"status":"ok","model_loaded":sorter is not None,
                        "model_loading":model_loading,"model_error":model_error})

@app.post("/predict")
def predict():
    start_loader()
    if not model_ready.wait(timeout=45):
        return jsonify({"error":"Model is still loading. Please wait a moment."}), 503
    with model_lock:
        current = sorter
        error = model_error
    if current is None:
        return jsonify({"error":"The recycling model could not load.","detail":error}), 503
    payload = request.get_json(silent=True)
    data = payload.get("image") if isinstance(payload, dict) else None
    if not isinstance(data, str) or not data:
        return jsonify({"error":"No camera frame received."}), 400
    if data.startswith("data:"):
        try:
            header, data = data.split(",", 1)
        except ValueError:
            return jsonify({"error":"Invalid camera frame."}), 400
        if not header.startswith("data:image/"):
            return jsonify({"error":"Expected a camera image."}), 400
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return jsonify({"error":"Invalid camera frame encoding."}), 400
    if not raw or len(raw) > 3 * 1024 * 1024:
        return jsonify({"error":"Camera frame is empty or too large."}), 413
    try:
        return jsonify(current.predict_bytes(raw))
    except ValueError as exc:
        return jsonify({"error":str(exc)}), 400
    except Exception:
        app.logger.exception("Live frame classification failed")
        return jsonify({"error":"Could not classify this frame."}), 500

@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error":"Camera frame is too large."}), 413

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT","5000")))
