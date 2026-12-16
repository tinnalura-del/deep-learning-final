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
    def __init__(self, checkpoint_path):
        self.device = torch.device("cpu")
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
        with checkpoint_path.open("rb") as f:
            first_line = f.readline(256)
        if b"git-lfs.github.com/spec" in first_line:
            raise RuntimeError("Model checkpoint is a Git LFS pointer, not the trained weights.")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if not isinstance(checkpoint, dict):
            raise RuntimeError("Invalid model checkpoint.")
        architecture = str(checkpoint.get("model_name", checkpoint.get("architecture", ""))).lower()
        if architecture not in ("mobilenet_v3_small", "mobilenetv3_small", "mobilenet-v3-small"):
            raise RuntimeError(f"Expected MobileNetV3-Small checkpoint, found {architecture or 'unknown'}.")
        self.class_names = checkpoint.get("class_names")
        if not isinstance(self.class_names, (list, tuple)) or not self.class_names:
            mapping = checkpoint.get("class_to_idx")
            if not isinstance(mapping, dict) or not mapping:
                raise RuntimeError("Checkpoint is missing class names.")
            self.class_names = [name for name, _ in sorted(mapping.items(), key=lambda x:x[1])]
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
        if not isinstance(state, dict):
            raise RuntimeError("Checkpoint is missing model weights.")
        size = checkpoint.get("image_size", checkpoint.get("input_size", 224))
        if isinstance(size, (list, tuple)):
            h, w = int(size[0]), int(size[1])
        else:
            h = w = int(size)
        self.model = models.mobilenet_v3_small(weights=None)
        self.model.classifier[3] = nn.Linear(self.model.classifier[3].in_features, len(self.class_names))
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.Resize((h,w)), transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
        self.guidance = {
            "cardboard":"Flatten and place in paper and cardboard recycling.",
            "paper":"Keep clean and dry; place in paper recycling.",
            "plastic":"Check the local rules for this type of plastic packaging.",
            "glass":"Place in the appropriate glass recycling container.",
            "metal":"Place in metal or mixed recycling where accepted.",
            "trash":"General waste — check local disposal guidance."
        }
        del checkpoint

    def predict_bytes(self, image_bytes):
        try:
            with Image.open(BytesIO(image_bytes)) as im:
                im.load()
                im = im.convert("RGB")
                im.thumbnail((1000,1000))
                tensor = self.transform(im).unsqueeze(0)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            raise ValueError("Camera frame could not be read.")
        start = time.perf_counter()
        with torch.inference_mode():
            probs = F.softmax(self.model(tensor), dim=1)[0].cpu()
        values, indices = torch.topk(probs, k=min(3, len(self.class_names)))
        idx = int(indices[0].item())
        label = str(self.class_names[idx])
        return {
            "prediction":label,
            "confidence_percent":round(float(probs[idx])*100,1),
            "alternatives":[{"class":str(self.class_names[int(i)]),"confidence_percent":round(float(v)*100,1)} for v,i in zip(values,indices)],
            "confidence_note":("Low-confidence result — reposition the item, improve lighting, and try again." if float(probs[idx]) < 0.55 else "Prediction confidence is a model score, not a guarantee of correct sorting."),
            "sorting_guidance":self.guidance.get(label.lower(),"Check local recycling guidance."),
            "inference_ms":round((time.perf_counter()-start)*1000,1)
        }
