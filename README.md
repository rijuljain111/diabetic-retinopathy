# RetinaScan AI — Diabetic Retinopathy Screening App

Interactive Frontend (`HTML/CSS/JS`) + Backend (`FastAPI`) ML app trained on **80%** of `diabetic-retinopathy-224x224-2019-data` (`2,929` images) and evaluated on the remaining **20%** (`733` unseen images) with **95.23%** accuracy and **0.9841** ROC-AUC.

## Run the Web App (Frontend + Backend)

1. Open PowerShell in `D:\Coding\diabetic-retinopathy`:
   ```powershell
   cd D:\Coding\diabetic-retinopathy
   uv run uvicorn app:app --host 127.0.0.1 --port 8000
   ```
2. Open your browser (Chrome / Edge) and go to:
   - **http://127.0.0.1:8000**

## Features
- **Upload Any Eye Scan:** Drag & drop or browse a retinal eye image to run live ML inference.
- **Test Unseen 20% Split:** Filter and click unseen test scans (`No_DR`, `Mild`, `Moderate`, `Severe`, `Proliferate_DR`) and compare predictions against the ground-truth labels.
- **Interactive Breakdown:** Confidence gauge, binary screening probabilities, 5-stage severity bars, and in-memory session history (no database required).

## CLI Scripts
- **Retrain 80/20 model:** `uv run python train.py`
- **Terminal single-image test:** `uv run python predict.py --image "path\to\eye.png"`
