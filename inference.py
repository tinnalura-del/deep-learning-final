from pathlib import Path
from io import BytesIO
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

class RecyclingSorter:
    def __init__(self, checkpoint_path):
        self.device = torch.device("cpu")
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
        with checkpoint_path.open("rb") as f:
            if b"git-lfs.github.com/spec" in f.readline(200):
                raise RuntimeError("Git LFS pointer found instead of the real trained checkpoint.")
        # Checkpoint format matches the uploaded MobileNetV3 training notebook.
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if checkpoint.get("architecture") != "mobilenet_v3_small":
            raise RuntimeError("Wrong model architecture. Expected MobileNetV3 Small checkpoint.")
        self.class_names = checkpoint["class_names"]
        image_size = int(checkpoint.get("image_size", 224))
        self.model = models.mobilenet_v3_small(weights=None)
        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(in_features, len(self.class_names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def predict_bytes(self, image_bytes):
        try:
            with Image.open(BytesIO(image_bytes)) as im:
                tensor = self.transform(im.convert("RGB")).unsqueeze(0).to(self.device)
        except (UnidentifiedImageError, OSError, ValueError):
            raise ValueError("Camera image is not readable. Capture it again.")
        start = time.perf_counter()
        with torch.inference_mode():
            probs = F.softmax(self.model(tensor), dim=1)[0]
        elapsed = (time.perf_counter() - start) * 1000
        scores = {name: round(float(probs[i]), 6) for i, name in enumerate(self.class_names)}
        idx = int(torch.argmax(probs))
        label = self.class_names[idx]
        guidance = {
            "cardboard": "Paper and cardboard recycling",
            "paper": "Paper recycling",
            "plastic": "Check local plastic packaging recycling rules",
            "glass": "Glass recycling",
            "metal": "Metal packaging recycling",
            "trash": "General waste — check local guidance"
        }
        return {
            "prediction": label,
            "confidence_percent": round(float(probs[idx]) * 100, 2),
            "probabilities": scores,
            "sorting_guidance": guidance.get(label.lower(), "Check local recycling guidance"),
            "inference_ms": round(elapsed, 2)
        }
