from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from pathlib import Path
from inference import RecyclingSorter, ALLOWED_EXTENSIONS

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

MODEL_PATH = BASE_DIR / "model" / "recycling_sorter_resnet18_best.pth"
sorter = RecyclingSorter(MODEL_PATH)

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    if request.method == "POST":
        if "image" not in request.files:
            error = "Please choose an image file."
        else:
            file = request.files["image"]
            if not file or file.filename == "":
                error = "No file was selected. Please choose an image."
            elif not allowed_file(file.filename):
                error = "Invalid file type. Please upload JPG, JPEG, or PNG."
            else:
                safe_name = secure_filename(file.filename)
                destination = UPLOAD_DIR / safe_name
                try:
                    file.save(destination)
                    result = sorter.predict(destination)
                    result["filename"] = safe_name
                except ValueError as exc:
                    error = str(exc)
                except Exception:
                    app.logger.exception("Prediction failed")
                    error = "The image could not be processed. Please try another image."
                finally:
                    if destination.exists():
                        destination.unlink()
    return render_template("index.html", result=result, error=error)

@app.errorhandler(413)
def too_large(_error):
    return render_template(
        "index.html", result=None,
        error="File is too large. Maximum upload size is 8 MB."
    ), 413

if __name__ == "__main__":
    # Local development only. Do not use Flask's debug server as a public production server.
    app.run(host="127.0.0.1", port=5000, debug=False)
