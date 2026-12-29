# RetinaScan AI — Diabetic Retinopathy Screening

[![Live App](https://img.shields.io/badge/Live%20Demo-diabetic--retinopathy--eight.vercel.app-06b6d4?style=for-the-badge&logo=vercel&logoColor=white)](https://diabetic-retinopathy-eight.vercel.app)

> **Live App:** [https://diabetic-retinopathy-eight.vercel.app](https://diabetic-retinopathy-eight.vercel.app)
>
> *Access note: Vercel Authentication (`Require Log In`) is currently enabled on this deployment. If you are viewing this outside the owner's Vercel team, the link will ask to sign in until Deployment Protection is turned off in Vercel Settings.*
>
> **Medical disclaimer:** Educational machine-learning screening demo trained on **clinical retinal fundus photographs** (not smartphone eye selfies). It is not a medical device or clinical diagnosis.

**RetinaScan AI** classifies retinal fundus photographs for **Diabetic Retinopathy (DR)** using a transfer-learned **ResNet18 + regularized Logistic Regression** pipeline, exported to a lightweight **CPU ONNX + NumPy** runtime so inference executes fast with zero PyTorch or scikit-learn dependencies in production.

---

## Machine Learning Theory & Pipeline

### 1. Dataset & Stratified Split
Trained and evaluated on the `sovitrath/diabetic-retinopathy-224x224-2019-data` pre-resized release of the **APTOS 2019 Blindness Detection** fundus image dataset (**3,662 images** across 5 clinical severity stages):

| Stage | Total Images | Binary Class | Unseen 20% Test |
| --- | --- | --- | --- |
| `No_DR` | `1,805` | No DR (`49.3%`) | `361` |
| `Mild` | `370` | DR (`50.7%` combined) | `74` |
| `Moderate` | `999` | DR | `200` |
| `Severe` | `193` | DR | `39` |
| `Proliferate_DR` | `295` | DR | `59` |
| **Total** | **3,662** | **1,805 No DR / 1,857 DR** | **733** |

Images are split using `train_test_split(test_size=0.20, random_state=42, stratify=y_stage)` → **2,929 training** and **733 unseen test** images.

### 2. Preprocessing & Feature Extraction
Every fundus image passes through identical preprocessing at both training and inference time:
1. Convert to `RGB` and resize bilinearly to `224 × 224`.
2. Scale pixel intensities by `1 / 255.0` and reshape to NCHW `float32`.
3. Normalize per channel with **ImageNet statistics**: $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$.
4. Feed through a frozen pretrained **ResNet18** backbone (`fc = nn.Identity()`) to extract a **512-dimensional visual embedding** $\mathbf{e} \in \mathbb{R}^{512}$.

### 3. Dual Linear Classification Heads
Two independent scikit-learn `StandardScaler → LogisticRegression(C=0.5, max_iter=2000, random_state=42)` heads are trained on the 512-dim embeddings:
- **Primary Binary Screening Head (`No_DR` vs `DR`):**
  $$x = \frac{\mathbf{e} - \boldsymbol{\mu}}{\boldsymbol{\sigma}}, \qquad P(\text{DR} \mid x) = \sigma\!\left(\operatorname{clip}(x W^{\top} + b,\; -50,\; 50)\right)$$
  classified positive at threshold `0.5`.
- **Secondary 5-Stage Severity Head:** numerically stable softmax over `No_DR`, `Mild`, `Moderate`, `Severe`, and `Proliferate_DR` logits.

### 4. Verified Held-Out Test Performance (n = 733)
Confusion matrix computed from `artifacts/test_split_20pct.csv`:

| | Predicted No DR | Predicted DR |
| --- | --- | --- |
| **Actual No DR** | **TN = 341** | FP = 20 |
| **Actual DR** | FN = 15 | **TP = 357** |

| Metric | Value |
| --- | --- |
| **Accuracy** | **95.23%** (`0.952251`) |
| **ROC-AUC** | **0.9841** (`0.984068`, stored in `dr_weights.npz`) |
| **Sensitivity (Recall)** | **95.97%** |
| **Specificity** | **94.46%** |
| **Precision** | **94.69%** |
| **F1 Score** | **95.33%** |

### 5. Lightweight ONNX + NumPy Deployment (`export_onnx.py` & `onnx_inference.py`)
To run cleanly inside Vercel's Python serverless limits without PyTorch:
- `resnet18.onnx` (`~44.7 MB`, opset `18`, dynamic batch axis `"batch"`): runs on `onnxruntime` (`CPUExecutionProvider`).
- `dr_weights.npz` (`~20.9 KB`): stores `float32` `StandardScaler` means/scales and `LogisticRegression` weights/intercepts for both heads plus saved test accuracy and ROC-AUC.
- Pure `numpy` computes standardization, sigmoid, and softmax in milliseconds.

---

## API & Frontend Features

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Serves single-page frontend (`frontend/index.html`) |
| `GET /api/health` | Runtime device (`cpu-onnx`), split sizes, accuracy, ROC-AUC, stages |
| `GET /api/samples?stage=all&limit=10` | Random sample from the 733 test split locally, or 10 curated test images (`sample_test_manifest.csv`) on Vercel |
| `GET /api/sample-image/{sample_id}` | Streams sample fundus PNG |
| `POST /api/predict` | Accepts multipart image upload (max `15 MB`, PNG/JPG/JPEG/WEBP/BMP); returns binary & 5-stage probabilities, latency (`inference_ms`), and rule-based guidance |
| `POST /api/predict-sample/{sample_id}` | Scores a sample image and compares against ground-truth labels (`matched_actual`) |

The UI (`frontend/`) provides drag-and-drop upload, stage-filtered unseen gallery browsing, SVG confidence ring, binary + 5-stage probability bars, ground-truth verification badge, and an in-memory session history (last 8 scans).

---

## Tech Stack & Key Files

- **Production Runtime (`requirements.txt`):** FastAPI, `onnxruntime`, `numpy`, `Pillow` (`@vercel/python` via `vercel.json`)
- **Training Group (`pyproject.toml`):** PyTorch, `torchvision`, `scikit-learn`, `joblib`, `onnx`, `onnxscript`, `pandas`, `tqdm`

| Path | Role |
| --- | --- |
| `train.py` / `model_utils.py` | Stratified split, ResNet18 embedding extraction, head training |
| `export_onnx.py` | Exports `artifacts/resnet18.onnx`, `artifacts/dr_weights.npz`, and 10-image Vercel gallery |
| `onnx_inference.py` | Zero-PyTorch ONNX + NumPy inference engine |
| `app.py` | FastAPI backend and static frontend host |
| `predict.py` | CLI single-image inference utility |
| `frontend/` | Vanilla HTML/CSS/JS screening UI |

---

## Run Locally

```bash
# Start web app (uses ONNX CPU runtime)
uv run uvicorn app:app --host 127.0.0.1 --port 8000

# Single image CLI prediction
uv run python predict.py --image "path\to\retinal_image.png"

# Optional: retrain & re-export (requires training dataset + train group deps)
uv run python train.py
uv run python export_onnx.py
```

**Environment Variables:** None required.

---

## Data Source & Attribution

The training and evaluation fundus photographs originate from the **APTOS 2019 Blindness Detection** dataset hosted on Kaggle by **Aravind Eye Hospital** and the **Asia Pacific Tele-Ophthalmology Society (APTOS)**, accessed via the pre-resized 224×224 mirror (`sovitrath/diabetic-retinopathy-224x224-2019-data`).

- **Original Competition & Dataset:** [APTOS 2019 Blindness Detection (Kaggle)](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
- **Resized 224×224 Package:** `sovitrath/diabetic-retinopathy-224x224-2019-data`

> Asia Pacific Tele-Ophthalmology Society, & Aravind Eye Hospital. (2019). *APTOS 2019 Blindness Detection* [Data set]. Kaggle. https://www.kaggle.com/competitions/aptos2019-blindness-detection

```bibtex
@misc{aptos2019blindness,
  author = {Aravind Eye Hospital and Asia Pacific Tele-Ophthalmology Society},
  title = {APTOS 2019 Blindness Detection},
  year = {2019},
  howpublished = {\url{https://www.kaggle.com/competitions/aptos2019-blindness-detection}},
  note = {Kaggle competition}
}
```

---

## Author

Built by **Rijul Jain** · Computer Science & Bioscience, Uka Tarsadia University, Bardoli  
Portfolio: [https://rijul-jain.vercel.app](https://rijul-jain.vercel.app)
