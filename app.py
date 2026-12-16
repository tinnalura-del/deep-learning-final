import base64
import binascii
import logging
import os
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "recycling_sorter_mobilenetv3_small.pth"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
app.logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

# Start the web server without waiting for PyTorch and the checkpoint to load.
# The model is imported and loaded once in a background thread.
sorter = None
model_loading = False
model_error = None
model_lock = threading.Lock()


def load_model_in_background():
    global sorter, model_loading, model_error
    with model_lock:
        if sorter is not None or model_loading:
            return
        model_loading = True

    try:
        app.logger.info("Starting background load of MobileNetV3-Small model.")
        from inference import RecyclingSorter
        loaded_sorter = RecyclingSorter(MODEL_PATH)
        with model_lock:
            sorter = loaded_sorter
            model_error = None
        app.logger.info("MobileNetV3-Small model loaded and ready.")
    except Exception as exc:
        with model_lock:
            model_error = str(exc)
        app.logger.exception("Could not load MobileNetV3-Small model.")
    finally:
        with model_lock:
            model_loading = False


model_loader_thread = threading.Thread(
    target=load_model_in_background,
    name="model-loader",
    daemon=True,
)
model_loader_thread.start()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    with model_lock:
        ready = sorter is not None
        loading = model_loading
        error = model_error
    return jsonify({
        "status": "ok",
        "model_loaded": ready,
        "model_loading": loading,
        "model_error": error,
        "architecture": "mobilenet_v3_small",
        "device": str(sorter.device) if ready else None,
    })


@app.post("/predict")
def predict():
    with model_lock:
        current_sorter = sorter
        loading = model_loading
        error = model_error

    if current_sorter is None:
        if loading:
            return jsonify({
                "error": "The recycling model is still starting. Please try again in about a minute."
            }), 503
        return jsonify({
            "error": "The recycling model is not ready. Please try again later.",
            "detail": error,
        }), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Please send a valid JSON request."}), 400

    data = payload.get("image")
    if not isinstance(data, str) or not data:
        return jsonify({"error": "No camera image received."}), 400

    if data.startswith("data:"):
        if "," not in data:
            return jsonify({"error": "Invalid image data URL."}), 400
        header, data = data.split(",", 1)
        if not header.startswith("data:image/"):
            return jsonify({"error": "Please capture a valid image."}), 400

    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return jsonify({"error": "Invalid camera image encoding."}), 400

    if not raw:
        return jsonify({"error": "The captured image is empty."}), 400
    if len(raw) > 8 * 1024 * 1024:
        return jsonify({"error": "Image is larger than 8 MB. Please capture a smaller image."}), 413

    try:
        result = current_sorter.predict_bytes(raw)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "The server could not classify this image. Please try again."
        }), 500


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Request too large. Please capture a smaller image."}), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
