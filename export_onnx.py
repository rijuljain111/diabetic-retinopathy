"""Export ResNet18 feature extractor to ONNX and classifier weights to NPZ for lightweight deployment."""

import csv
import shutil
from pathlib import Path

import joblib
import numpy as np
import torch

from model_utils import STAGE_NAMES, build_feature_extractor

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "dr_model.joblib"
ONNX_PATH = ARTIFACTS_DIR / "resnet18.onnx"
WEIGHTS_PATH = ARTIFACTS_DIR / "dr_weights.npz"
TEST_MANIFEST_PATH = ARTIFACTS_DIR / "test_split_20pct.csv"
SAMPLE_DIR = PROJECT_DIR / "sample_test_images"
SAMPLE_MANIFEST_PATH = ARTIFACTS_DIR / "sample_test_manifest.csv"


def export_model() -> None:
    device = torch.device("cpu")
    extractor = build_feature_extractor(device)
    dummy_input = torch.randn(1, 3, 224, 224, device=device)

    torch.onnx.export(
        extractor,
        dummy_input,
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    print(f"Exported ONNX backbone to: {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1e6:.2f} MB)")

    bundle = joblib.load(MODEL_PATH)
    bin_pipe = bundle["binary_clf"]
    stg_pipe = bundle["stage_clf"]

    np.savez_compressed(
        WEIGHTS_PATH,
        bin_mean=bin_pipe.named_steps["scaler"].mean_.astype(np.float32),
        bin_scale=bin_pipe.named_steps["scaler"].scale_.astype(np.float32),
        bin_coef=bin_pipe.named_steps["clf"].coef_.astype(np.float32),
        bin_intercept=bin_pipe.named_steps["clf"].intercept_.astype(np.float32),
        stg_mean=stg_pipe.named_steps["scaler"].mean_.astype(np.float32),
        stg_scale=stg_pipe.named_steps["scaler"].scale_.astype(np.float32),
        stg_coef=stg_pipe.named_steps["clf"].coef_.astype(np.float32),
        stg_intercept=stg_pipe.named_steps["clf"].intercept_.astype(np.float32),
        test_accuracy=np.array([bundle["test_accuracy"]], dtype=np.float32),
        test_roc_auc=np.array([bundle["test_roc_auc"]], dtype=np.float32),
    )
    print(f"Exported classifier weights to: {WEIGHTS_PATH} ({WEIGHTS_PATH.stat().st_size / 1e3:.2f} KB)")


def export_sample_gallery(per_stage: int = 2) -> None:
    if SAMPLE_DIR.exists():
        shutil.rmtree(SAMPLE_DIR)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    by_stage: dict[str, list[dict[str, str]]] = {s: [] for s in STAGE_NAMES}
    with TEST_MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            stg = row["actual_stage"]
            if stg in by_stage and len(by_stage[stg]) < per_stage:
                by_stage[stg].append(row)

    selected = []
    for stg in STAGE_NAMES:
        for row in by_stage[stg]:
            src = Path(row["image_path"])
            if src.exists():
                dst = SAMPLE_DIR / f"{stg}_{src.name}"
                shutil.copy2(src, dst)
                selected.append({
                    "image_path": f"sample_test_images/{dst.name}",
                    "actual_binary": row["actual_binary"],
                    "actual_stage": stg,
                })

    with SAMPLE_MANIFEST_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "actual_binary", "actual_stage"])
        writer.writeheader()
        writer.writerows(selected)

    print(f"Copied {len(selected)} unseen 20% sample images to {SAMPLE_DIR}")


if __name__ == "__main__":
    export_model()
    export_sample_gallery()
