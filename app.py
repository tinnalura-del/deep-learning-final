import base64
import binascii
import logging
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from inference import RecyclingSorter

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "recycling_sorter_mobilenetv3_small.pth"

app = Flask(__name__)
# Base64 adds overhead, so allow enough room for an image up to 8 MB.
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
app.logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

# Load the model once per Gunicorn worker, not once per prediction.
sorter = RecyclingSorter(MODEL_PATH)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": sorter is not None,
        "architecture": "mobilenet_v3_small",
        "device": str(sorter.device),
    })


@app.post("/predict")
def predict():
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
        return jsonify({"error": "Image is larger than 8 MB. Please capture again."}), 413

    try:
        result = sorter.predict_bytes(raw)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "The server could not classify this image. Check the Render application logs."
        }), 500


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Request too large. Please capture a smaller image."}), 413


if __name__ == "__main__":
    # Local testing only. Render should start the app with Gunicorn.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
