from io import BytesIO
from pathlib import Path
import os
import time

# Keep CPU thread usage modest on small Render instances.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

# Avoid excessive CPU thread creation on a small instance.
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    # PyTorch may already have initialised its inter-op pool.
    pass


class RecyclingSorter:
    """CPU inference wrapper for the project's exported ResNet-18 checkpoint."""

    def __init__(self, checkpoint_path):
        self.device = torch.device("cpu")
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Trained ResNet-18 checkpoint not found: {checkpoint_path}. "
                "Upload recycling_sorter_resnet18_best.pth into the model/ folder."
            )

        # Detect an accidentally committed Git LFS pointer file.
        with checkpoint_path.open("rb") as file_obj:
            first_line = file_obj.readline(256)
        if b"git-lfs.github.com/spec" in first_line:
            raise RuntimeError(
                "The model file is only a Git LFS pointer. Upload the real .pth checkpoint."
            )

        # The export described in README stores a plain dictionary of tensors/metadata.
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=True
            )
        except TypeError:
            # Compatibility with PyTorch versions that do not accept weights_only.
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if not isinstance(checkpoint, dict):
            raise RuntimeError("Invalid checkpoint: expected a dictionary.")

        architecture = str(checkpoint.get("architecture", "")).lower()
        if architecture != "resnet18":
            raise RuntimeError(
                f"Wrong checkpoint architecture: {architecture or 'not specified'}. "
                "This deployment expects the ResNet-18 checkpoint."
            )

        self.class_names = checkpoint.get("class_names")
        if not isinstance(self.class_names, (list, tuple)) or not self.class_names:
            raise RuntimeError("Checkpoint is missing its class_names list.")

        state_dict = checkpoint.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise RuntimeError("Checkpoint is missing model_state_dict.")

        input_size = checkpoint.get("input_size", [224, 224])
        if isinstance(input_size, int):
            height = width = input_size
        elif isinstance(input_size, (list, tuple)) and len(input_size) == 2:
            height, width = int(input_size[0]), int(input_size[1])
        else:
            raise RuntimeError("Checkpoint input_size must be an integer or [height, width].")

        norm = checkpoint.get("normalization", {})
        mean = norm.get("mean", [0.485, 0.456, 0.406])
        std = norm.get("std", [0.229, 0.224, 0.225])
        if len(mean) != 3 or len(std) != 3:
            raise RuntimeError("Checkpoint normalization must contain three RGB values.")

        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.class_names))
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "The checkpoint weights do not match the expected ResNet-18 model. "
                "Confirm that this is recycling_sorter_resnet18_best.pth from your training export."
            ) from exc

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((height, width)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        # Release the checkpoint dictionary after its weights have been copied.
        del checkpoint
        self.guidance = {
            "cardboard": "Paper and cardboard recycling",
            "paper": "Paper recycling",
            "plastic": "Check local plastic packaging recycling rules",
            "glass": "Glass recycling",
            "metal": "Metal packaging recycling",
            "trash": "General waste — check local guidance",
        }

    def predict_bytes(self, image_bytes):
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                image.load()
                image = image.convert("RGB")
                # Prevent very large images from using excessive memory.
                image.thumbnail((1600, 1600))
                tensor = self.transform(image).unsqueeze(0)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            raise ValueError("Camera image is not readable. Capture it again.")

        start = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = F.softmax(logits, dim=1)[0].cpu()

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
