"""Train a Diabetic Retinopathy classifier using an 80/20 train-test split."""

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model_utils import (
    BINARY_NAMES,
    STAGE_NAMES,
    build_feature_extractor,
    collect_dataset_samples,
    load_image_tensor,
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "colored_images"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "dr_model.joblib"
TEST_MANIFEST_PATH = ARTIFACTS_DIR / "test_split_20pct.csv"


class EyeImageDataset(Dataset):
    def __init__(self, image_paths: list[Path]) -> None:
        self.image_paths = image_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return load_image_tensor(self.image_paths[idx])


@torch.no_grad()
def extract_all_embeddings(
    image_paths: list[Path], extractor: torch.nn.Module, device: torch.device, batch_size: int = 64
) -> np.ndarray:
    """Compute ResNet18 embeddings for a list of images in batches."""
    dataset = EyeImageDataset(image_paths)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    chunks = []
    for batch in tqdm(loader, desc="Extracting eye features", unit="batch"):
        feats = extractor(batch.to(device)).cpu().numpy()
        chunks.append(feats)
    return np.vstack(chunks)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    paths, y_binary, y_stage = collect_dataset_samples(DATA_DIR)
    total = len(paths)
    print(f"Total images found: {total}")
    print(f"  No_DR (0): {(y_binary == 0).sum()}")
    print(f"  DR    (1): {(y_binary == 1).sum()}")

    # 80% training, 20% testing (stratified by severity stage so both splits match class balance)
    indices = np.arange(total)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=y_stage,
    )
    print(f"\nSplit -> Train (80%): {len(train_idx)} images | Test (20%): {len(test_idx)} images")

    extractor = build_feature_extractor(device)
    X_all = extract_all_embeddings(paths, extractor, device)

    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_bin_train, y_bin_test = y_binary[train_idx], y_binary[test_idx]
    y_stage_train, y_stage_test = y_stage[train_idx], y_stage[test_idx]

    # Binary classifier: No Diabetic Retinopathy vs Diabetic Retinopathy
    binary_clf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=42)),
    ])
    binary_clf.fit(X_train, y_bin_train)

    # Secondary 5-stage classifier for informational severity detail
    stage_clf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=42)),
    ])
    stage_clf.fit(X_train, y_stage_train)

    # Evaluate strictly on the remaining 20% test set
    y_pred = binary_clf.predict(X_test)
    y_prob = binary_clf.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_bin_test, y_pred)
    roc = roc_auc_score(y_bin_test, y_prob)
    cm = confusion_matrix(y_bin_test, y_pred)

    print("\n=== 20% TEST SET RESULTS (Binary: DR vs No DR) ===")
    print(f"Accuracy : {acc * 100:.2f}%")
    print(f"ROC-AUC  : {roc:.4f}")
    print("\nConfusion Matrix (rows=Actual, cols=Predicted):")
    print(f"  Actual No_DR -> Pred No_DR: {cm[0, 0]} | Pred DR: {cm[0, 1]}")
    print(f"  Actual DR    -> Pred No_DR: {cm[1, 0]} | Pred DR: {cm[1, 1]}")
    print("\nClassification Report:")
    print(classification_report(y_bin_test, y_pred, target_names=BINARY_NAMES, digits=4))

    stage_pred = stage_clf.predict(X_test)
    stage_acc = accuracy_score(y_stage_test, stage_pred)
    print(f"5-Stage Severity Test Accuracy: {stage_acc * 100:.2f}% ({', '.join(STAGE_NAMES)})")

    # Save trained classifiers and test manifest
    joblib.dump(
        {
            "binary_clf": binary_clf,
            "stage_clf": stage_clf,
            "binary_names": BINARY_NAMES,
            "stage_names": STAGE_NAMES,
            "test_accuracy": float(acc),
            "test_roc_auc": float(roc),
        },
        MODEL_PATH,
    )
    print(f"\nSaved trained model to: {MODEL_PATH}")

    with TEST_MANIFEST_PATH.open("w", encoding="utf-8") as f:
        f.write("image_path,actual_binary,actual_stage,predicted_binary,predicted_dr_prob\n")
        for idx, pred_lbl, prob in zip(test_idx, y_pred, y_prob):
            actual_bin = BINARY_NAMES[y_binary[idx]]
            actual_stg = STAGE_NAMES[y_stage[idx]]
            pred_bin = BINARY_NAMES[pred_lbl]
            f.write(f'"{paths[idx]}",{actual_bin},{actual_stg},{pred_bin},{prob:.4f}\n')
    print(f"Saved 20% test split manifest to: {TEST_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
