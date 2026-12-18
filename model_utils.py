"""Shared model loading, preprocessing, and prediction utilities."""

from io import BytesIO
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

STAGE_NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
BINARY_NAMES = ["No Diabetic Retinopathy", "Diabetic Retinopathy"]
TORCH_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "torch"

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_feature_extractor(device: torch.device) -> nn.Module:
    """Load a pretrained ResNet18 backbone without its final classification layer."""
    TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(TORCH_CACHE_DIR))
    weights = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone.eval()
    backbone.to(device)
    return backbone


def load_image_tensor(image_path: Path) -> torch.Tensor:
    """Open an image file as RGB and convert it to a normalized 224x224 tensor."""
    with Image.open(image_path) as img:
        return IMAGE_TRANSFORM(img.convert("RGB"))


def bytes_to_tensor(image_bytes: bytes) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Decode raw image bytes into a normalized 224x224 tensor and original (width, height)."""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            width, height = img.size
            tensor = IMAGE_TRANSFORM(img.convert("RGB"))
            return tensor, (width, height)
    except UnidentifiedImageError as exc:
        raise ValueError("Unsupported or corrupted image file. Please upload PNG, JPG, JPEG, WEBP, or BMP.") from exc


@torch.no_grad()
def predict_from_bytes(
    image_bytes: bytes,
    bundle: dict[str, Any],
    extractor: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Run binary DR and 5-stage severity inference on raw image bytes."""
    tensor, (width, height) = bytes_to_tensor(image_bytes)
    features = extractor(tensor.unsqueeze(0).to(device)).cpu().numpy()

    binary_clf = bundle["binary_clf"]
    stage_clf = bundle["stage_clf"]

    bin_probs = binary_clf.predict_proba(features)[0]
    bin_pred = int(binary_clf.predict(features)[0])
    stage_probs = stage_clf.predict_proba(features)[0]
    stage_pred = int(stage_clf.predict(features)[0])

    return {
        "has_dr": bool(bin_pred == 1),
        "diagnosis": BINARY_NAMES[bin_pred],
        "confidence": round(float(bin_probs[bin_pred]) * 100.0, 2),
        "binary_probabilities": {
            "no_dr": round(float(bin_probs[0]) * 100.0, 2),
            "dr": round(float(bin_probs[1]) * 100.0, 2),
        },
        "estimated_stage": STAGE_NAMES[stage_pred],
        "stage_confidence": round(float(stage_probs[stage_pred]) * 100.0, 2),
        "stage_probabilities": {
            name: round(float(prob) * 100.0, 2)
            for name, prob in zip(STAGE_NAMES, stage_probs)
        },
        "image_dimensions": {"width": width, "height": height},
    }


def collect_dataset_samples(data_dir: Path) -> Tuple[list[Path], np.ndarray, np.ndarray]:
    """Scan class folders and return image paths, binary labels (0/1), and stage labels (0-4)."""
    paths: list[Path] = []
    binary_labels: list[int] = []
    stage_labels: list[int] = []

    for stage_idx, stage_name in enumerate(STAGE_NAMES):
        folder = data_dir / stage_name
        if not folder.exists():
            raise FileNotFoundError(f"Expected class folder not found: {folder}")

        is_dr = 0 if stage_name == "No_DR" else 1
        for img_path in sorted(folder.iterdir()):
            if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                paths.append(img_path)
                binary_labels.append(is_dr)
                stage_labels.append(stage_idx)

    return paths, np.array(binary_labels), np.array(stage_labels)
