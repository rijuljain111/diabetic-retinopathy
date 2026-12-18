"""Predict Diabetic Retinopathy from a single eye photo via CLI."""

import argparse
from pathlib import Path

import joblib
import torch

from model_utils import build_feature_extractor, predict_from_bytes

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "artifacts" / "dr_model.joblib"


def predict_eye_image(image_path: Path) -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run 'uv run python train.py' first."
        )
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    bundle = joblib.load(MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = build_feature_extractor(device)
    result = predict_from_bytes(image_path.read_bytes(), bundle, extractor, device)

    print("\n=== EYE SCAN PREDICTION ===")
    print(f"Image      : {image_path}")
    print(f"Diagnosis  : {result['diagnosis'].upper()}")
    print(f"Confidence : {result['confidence']:.2f}%")
    print(
        f"Breakdown  : No DR = {result['binary_probabilities']['no_dr']:.2f}% | "
        f"Diabetic Retinopathy = {result['binary_probabilities']['dr']:.2f}%"
    )
    print(
        f"Est. Stage : {result['estimated_stage']} "
        f"({result['stage_confidence']:.2f}%)"
    )
    print(
        "\nNote: This demo model is trained on retinal fundus photographs (inside of the eye) "
        "and is for educational use only, not a medical diagnosis."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check an eye image for Diabetic Retinopathy."
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an eye image file (.png, .jpg, .jpeg).",
    )
    args = parser.parse_args()

    raw_path = args.image
    if not raw_path:
        raw_path = input("Enter the full path to your eye photo: ").strip().strip('"').strip("'")

    predict_eye_image(Path(raw_path))


if __name__ == "__main__":
    main()
