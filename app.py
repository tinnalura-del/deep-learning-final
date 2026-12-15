from flask import Flask, render_template, request, jsonify
from pathlib import Path
from inference import RecyclingSorter
import base64, binascii

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "recycling_sorter_mobilenetv3_small.pth"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
sorter = RecyclingSorter(MODEL_PATH)

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": True, "device": str(sorter.device)})

@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    data = payload.get("image", "")
    if not isinstance(data, str) or not data:
        return jsonify({"error": "No camera image received."}), 400
    if data.startswith("data:") and "," in data:
        header, data = data.split(",", 1)
        if "image/" not in header:
            return jsonify({"error": "Please capture a valid image."}), 400
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return jsonify({"error": "Invalid camera image encoding."}), 400
    if not raw or len(raw) > 8 * 1024 * 1024:
        return jsonify({"error": "Image is empty or larger than 8 MB."}), 413
    try:
        return jsonify(sorter.predict_bytes(raw))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check Render application logs."}), 500

@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image too large. Please capture again."}), 413

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
