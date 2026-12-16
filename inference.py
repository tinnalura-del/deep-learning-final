from io import BytesIO
from pathlib import Path
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


class RecyclingSorter:
    """CPU inference wrapper for the trained MobileNetV3-Small checkpoint."""

    def __init__(self, checkpoint_path):
        self.device = torch.device("cpu")
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Trained MobileNetV3-Small checkpoint not found: {checkpoint_path}"
            )

        with checkpoint_path.open("rb") as file_obj:
            first_line = file_obj.readline(256)
        if b"git-lfs.github.com/spec" in first_line:
            raise RuntimeError(
                "The model file is only a Git LFS pointer. Render must download the real "
                "MobileNetV3-Small checkpoint from Git LFS."
            )

        try:
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if not isinstance(checkpoint, dict):
            raise RuntimeError("Invalid checkpoint: expected a dictionary.")

        # Training notebook exports model_name; accept architecture as an alias.
        architecture = str(
            checkpoint.get("model_name", checkpoint.get("architecture", ""))
        ).lower()
        if architecture not in ("mobilenet_v3_small", "mobilenetv3_small", "mobilenet-v3-small"):
            raise RuntimeError(
                f"Wrong checkpoint architecture: {architecture or 'not specified'}. "
                "This deployment requires the MobileNetV3-Small checkpoint."
            )

        self.class_names = checkpoint.get("class_names")
        if not isinstance(self.class_names, (list, tuple)) or not self.class_names:
            class_to_idx = checkpoint.get("class_to_idx")
            if isinstance(class_to_idx, dict) and class_to_idx:
                self.class_names = [
                    name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
                ]
            else:
                raise RuntimeError("Checkpoint is missing class_names/class_to_idx.")

        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
        if not isinstance(state_dict, dict):
            raise RuntimeError("Checkpoint is missing model_state_dict.")

        image_size = checkpoint.get("image_size", checkpoint.get("input_size", 224))
        if isinstance(image_size, (list, tuple)):
            if len(image_size) != 2:
                raise RuntimeError("Checkpoint image_size must be an integer or [height, width].")
            height, width = int(image_size[0]), int(image_size[1])
        else:
            height = width = int(image_size)

        self.model = models.mobilenet_v3_small(weights=None)
        self.model.classifier[3] = nn.Linear(
            self.model.classifier[3].in_features, len(self.class_names)
        )
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "The checkpoint weights do not match MobileNetV3-Small. "
                "Confirm the saved checkpoint is from the MobileNetV3-Small training notebook."
            ) from exc

        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((height, width)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        del checkpoint
        self.guidance = {
            "cardboard": "Paper and cardboard recycling",
            "paper": "Paper recycling",
            "plastic": "Check local plastic packaging recycling rules",
            "glass": "Glass recycling",
            "metal": "Metal recycling",
            "trash": "General waste — check local guidance",
        }

    def predict_bytes(self, image_bytes):
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                image.load()
                image = image.convert("RGB")
                image.thumbnail((1600, 1600))
                tensor = self.transform(image).unsqueeze(0)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            raise ValueError("Camera image is not readable. Capture it again.")

        start = time.perf_counter()
        with torch.inference_mode():
            probabilities = F.softmax(self.model(tensor), dim=1)[0].cpu()

        elapsed_ms = (time.perf_counter() - start) * 1000
        scores = {
            name: round(float(probabilities[index]), 6)
            for index, name in enumerate(self.class_names)
        }
        predicted_index = int(torch.argmax(probabilities).item())
        label = self.class_names[predicted_index]

        return {
            "prediction": label,
            "confidence_percent": round(float(probabilities[predicted_index]) * 100, 2),
            "probabilities": scores,
            "sorting_guidance": self.guidance.get(
                str(label).lower(), "Check local recycling guidance"
            ),
            "inference_ms": round(elapsed_ms, 2),
        }
