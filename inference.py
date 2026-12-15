
from pathlib import Path
from io import BytesIO
import time

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms


class RecyclingSorter:
    def __init__(self, checkpoint_path):
        self.device = torch.device("cpu")
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        self.class_names = checkpoint["class_names"]
        self.image_size = int(checkpoint.get("image_size", 224))

        self.model = models.mobilenet_v3_small(weights=None)

        self.model.classifier[3] = nn.Linear(
            self.model.classifier[3].in_features,
            len(self.class_names)
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    def predict_bytes(self, image_bytes):
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                image = image.convert("RGB")
                tensor = self.transform(image).unsqueeze(0)

        except (UnidentifiedImageError, OSError, ValueError):
            raise ValueError("Invalid image. Please capture again.")

        start = time.perf_counter()

        with torch.inference_mode():
            output = self.model(tensor)
            probabilities = torch.softmax(output, dim=1)[0]

        elapsed = (time.perf_counter() - start) * 1000

        index = int(torch.argmax(probabilities).item())
        prediction = self.class_names[index]

        guidance = {
            "cardboard": "Place in the cardboard recycling bin.",
            "glass": "Place in the glass recycling bin.",
            "metal": "Place in the metal packaging recycling bin.",
            "paper": "Place in the paper recycling bin.",
            "plastic": "Check local recycling rules for plastic.",
            "trash": "Place in the general waste bin."
        }

        scores = {
            name: round(float(probabilities[i]) * 100, 2)
            for i, name in enumerate(self.class_names)
        }

        return {
            "prediction": prediction,
            "confidence_percent": round(
                float(probabilities[index]) * 100, 2
            ),
            "probabilities": scores,
            "sorting_guidance": guidance.get(
                prediction, "Check local recycling guidance."
            ),
            "inference_ms": round(elapsed, 2)
        }
