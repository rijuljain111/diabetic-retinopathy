"""Lightweight ONNX + NumPy inference (no PyTorch or scikit-learn required at runtime)."""

from io import BytesIO
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

STAGE_NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
BINARY_NAMES = ["No Diabetic Retinopathy", "Diabetic Retinopathy"]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def preprocess_bytes(image_bytes: bytes) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Decode raw image bytes into NCHW float32 tensor (1, 3, 224, 224) and original (W, H)."""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            width, height = img.size
            resized = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            nchw = np.transpose(arr, (2, 0, 1))[None, ...]
            normalized = (nchw - IMAGENET_MEAN) / IMAGENET_STD
            return normalized, (width, height)
    except UnidentifiedImageError as exc:
        raise ValueError(
            "Unsupported or corrupted image file. Please upload PNG, JPG, JPEG, WEBP, or BMP."
        ) from exc


class OnnxRetinaPredictor:
    """Self-contained ONNX ResNet18 + linear classifier predictor."""

    def __init__(self, onnx_path: Path, weights_path: Path) -> None:
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        w = np.load(weights_path)
        self.bin_mean = w["bin_mean"]
        self.bin_scale = w["bin_scale"]
        self.bin_coef = w["bin_coef"]
        self.bin_intercept = w["bin_intercept"]

        self.stg_mean = w["stg_mean"]
        self.stg_scale = w["stg_scale"]
        self.stg_coef = w["stg_coef"]
        self.stg_intercept = w["stg_intercept"]

        self.test_accuracy = float(w["test_accuracy"][0])
        self.test_roc_auc = float(w["test_roc_auc"][0])

    def predict_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        tensor, (width, height) = preprocess_bytes(image_bytes)
        embedding = self.session.run(None, {self.input_name: tensor})[0]

        # Binary LogisticRegression
        x_bin = (embedding - self.bin_mean) / self.bin_scale
        logit = (x_bin @ self.bin_coef.T + self.bin_intercept)[0, 0]
        p_dr = float(_sigmoid(np.array([logit]))[0])
        p_no_dr = 1.0 - p_dr
        bin_pred = 1 if p_dr >= 0.5 else 0
        bin_probs = [p_no_dr, p_dr]

        # 5-stage LogisticRegression
        x_stg = (embedding - self.stg_mean) / self.stg_scale
        logits_stg = x_stg @ self.stg_coef.T + self.stg_intercept
        stage_probs = _softmax(logits_stg)[0]
        stage_pred = int(np.argmax(stage_probs))

        return {
            "has_dr": bool(bin_pred == 1),
            "diagnosis": BINARY_NAMES[bin_pred],
            "confidence": round(float(bin_probs[bin_pred]) * 100.0, 2),
            "binary_probabilities": {
                "no_dr": round(p_no_dr * 100.0, 2),
                "dr": round(p_dr * 100.0, 2),
            },
            "estimated_stage": STAGE_NAMES[stage_pred],
            "stage_confidence": round(float(stage_probs[stage_pred]) * 100.0, 2),
            "stage_probabilities": {
                name: round(float(prob) * 100.0, 2)
                for name, prob in zip(STAGE_NAMES, stage_probs)
            },
            "image_dimensions": {"width": width, "height": height},
        }
