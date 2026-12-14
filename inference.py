from pathlib import Path
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

class RecyclingSorter:
    def __init__(self, checkpoint_path):
        self.device = torch.device("cpu")  # required laptop CPU deployment
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint_path}. "
                "Copy the exported .pth file into the model/ folder."
            )
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.class_names = checkpoint["class_names"]
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.class_names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ])

    def predict(self, image_path):
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                tensor = self.transform(image).unsqueeze(0).to(self.device)
        except (UnidentifiedImageError, OSError, ValueError):
            raise ValueError("The uploaded file is not a readable image.")

        # Warm-up is performed separately in benchmark_cpu.py; this measures one request.
        start = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = F.softmax(logits, dim=1)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000

        scores = {
            label: round(float(probabilities[i]), 6)
            for i, label in enumerate(self.class_names)
        }
        pred_idx = int(torch.argmax(probabilities))
        return {
            "prediction": self.class_names[pred_idx],
            "confidence": float(probabilities[pred_idx]),
            "confidence_percent": round(float(probabilities[pred_idx]) * 100, 2),
            "probabilities": scores,
            "inference_ms": round(elapsed_ms, 2)
        }
