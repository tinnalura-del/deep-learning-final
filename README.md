# Recycling Sorter — Flask deployment

## 1. Export from Google Colab

Run this after training and after `best_model`, `class_names`, and `best_experiment`
have been defined. The model checkpoint contains the learned weights and labels.
The preprocessing configuration is written separately so the deployment settings
are documented and can be checked.

```python
from pathlib import Path
import json, shutil, torch

EXPORT_DIR = Path("/content/recycling_sorter_export")
EXPORT_DIR.mkdir(exist_ok=True)

checkpoint = {
    "model_state_dict": best_model.cpu().state_dict(),
    "class_names": list(class_names),
    "architecture": "resnet18",
    "num_classes": len(class_names),
    "selected_experiment": best_experiment,
    "input_size": [224, 224],
    "normalization": {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225]
    }
}
torch.save(checkpoint, EXPORT_DIR / "recycling_sorter_resnet18_best.pth")

config = {
    "architecture": "resnet18",
    "input_size": [224, 224],
    "class_names": list(class_names),
    "normalization": {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225]
    },
    "colour_mode": "RGB",
    "inference": "softmax over six output logits"
}
(EXPORT_DIR / "config.json").write_text(json.dumps(config, indent=2))
(EXPORT_DIR / "labels.txt").write_text("\\n".join(class_names) + "\\n")

print("Exported files:", [p.name for p in EXPORT_DIR.iterdir()])
```

Download `recycling_sorter_resnet18_best.pth`, `config.json`, and `labels.txt`
from Colab. Place the `.pth` file in this project's `model/` directory.
Keep the config and labels with the project as audit/documentation artefacts.
Do not export the test images or include them in the application.

## 2. Project layout

```text
recycling-sorter/
├── app.py
├── inference.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
├── model/
│   └── recycling_sorter_resnet18_best.pth
└── uploads/                 # temporary; uploaded image is deleted after prediction
```

## 3. Architecture

```text
User's browser
     |
     | multipart/form-data image upload
     v
Flask route (app.py)
     | validates file extension, empty input and upload size
     v
Inference module (inference.py)
     | opens image, converts RGB, resizes to 224x224,
     | applies ImageNet normalisation
     v
ResNet-18 model + exported weights
     |
     | logits -> softmax probabilities
     v
Flask HTML response: predicted class + confidence + probabilities
```

- **Browser:** selects and submits the image; displays the result.
- **Flask route:** receives the request, checks the input, handles errors and renders HTML.
- **Inference module:** performs exactly the deterministic evaluation preprocessing used in the notebook and runs CPU inference.
- **Model artefact:** ResNet-18 architecture, learned state dictionary and class ordering. `config.json` records preprocessing and architecture settings; `labels.txt` is a human-readable class list.

## 4. Install and run (README commands)

Python 3.10 or 3.11 is recommended. From the project root:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\\Scripts\\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy the exported checkpoint into `model/recycling_sorter_resnet18_best.pth`, then:
```bash
python app.py
```

Open `http://127.0.0.1:5000` in a browser. Stop with Ctrl+C.
The Flask development server is for local coursework demonstration only.

## 5. Evidence to collect for the report

Do not invent these results. Run the application on the laptop/CPU and insert
your actual screenshots and measurements.

### A. Interface screenshots
1. Input screenshot: browser page showing the selected image filename before submission.
2. Result screenshot: prediction, confidence percentage, class probabilities and purpose/limitation statement.
3. Invalid input screenshot: upload a `.txt` file or submit without selecting a file; show the validation message.

### B. Notebook/application parity
Use the exact same three image files in both environments. In the notebook, run
the same evaluation transform and save probabilities in class order. Example:

```python
import csv, torch
import torch.nn.functional as F
from pathlib import Path

parity_images = ["/content/parity_1.jpg", "/content/parity_2.jpg", "/content/parity_3.jpg"]
best_model.eval()
with open("/content/notebook_parity.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image"] + list(class_names))
    for image_path in parity_images:
        image = Image.open(image_path).convert("RGB")
        x = eval_transform(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            probs = F.softmax(best_model(x), dim=1)[0].cpu().numpy()
        writer.writerow([Path(image_path).name] + [f"{p:.8f}" for p in probs])
```

In the app, upload those same files one at a time and record the probability
vector shown on the result page. Compare each class probability to the notebook
value; report agreement to 2–3 decimal places. Small differences can occur from
hardware/software numerical kernels. The predicted class should match unless
there is a near-tie. Do not compare different image files or different class orders.

### C. Three genuinely unseen images
Choose at least three images that were not used in training, validation or testing
(e.g. your own photographs of clean packaging, a glass container and a metal can).
Do not use images downloaded from the TrashNet dataset. Record source, predicted
class and confidence. If you use web images, record the source URL and access date.
A model confidence score is not proof that the prediction is correct.

### D. Invalid input
Try a `.txt` file and an empty submission. Record the exact message shown.
The app also rejects unreadable image files and files larger than 8 MB.

### E. CPU timing
Run `python benchmark_cpu.py path/to/your_test_image.jpg` after installing dependencies.
Record the output and laptop CPU model. The script warms up the model before timing
and reports the mean of repeated forward passes; it excludes browser/network time.

## 6. Report-ready evidence table (fill with actual results)

| Evidence | Input / condition | Result |
|---|---|---|
| Parity 1 | same image in notebook and app | [fill probabilities / maximum difference] |
| Parity 2 | same image in notebook and app | [fill probabilities / maximum difference] |
| Parity 3 | same image in notebook and app | [fill probabilities / maximum difference] |
| Unseen 1 | [source / description] | [class, confidence] |
| Unseen 2 | [source / description] | [class, confidence] |
| Unseen 3 | [source / description] | [class, confidence] |
| Invalid input | `.txt` or empty submission | [message displayed] |
| CPU latency | laptop CPU, warmed-up inference | [mean milliseconds] |

## 7. Honest interpretation

This is a six-class image classifier based on TrashNet, not a complete waste-management
decision system. It predicts among the labels represented in its training data:
cardboard, glass, metal, paper, plastic and trash (the exact alphabetical order is
loaded from the checkpoint). It may be unreliable for mixed materials, dirty or
occluded items, unusual packaging, backgrounds unlike the training data, and items
outside these six categories. Confidence is the model's softmax score, not a calibrated
probability that the answer is correct. Follow local council recycling guidance.

## 8. Reproducibility checklist

- [ ] Exported checkpoint copied to `model/`.
- [ ] `config.json` and `labels.txt` retained with the artefacts.
- [ ] App runs on CPU from a clean virtual environment.
- [ ] Three parity inputs compared in identical class order.
- [ ] Three unseen images tested and documented.
- [ ] Invalid file and empty submission handled without a crash.
- [ ] CPU timing measured on the actual laptop.
- [ ] Input and result screenshots inserted into Section VIII.
