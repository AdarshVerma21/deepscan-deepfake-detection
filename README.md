# DeepScan: Deepfake Detection & Generalization Framework

[![CI](https://github.com/AdarshVerma21/deepscan-deepfake-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/AdarshVerma21/deepscan-deepfake-detection/actions/workflows/ci.yml)

End-to-end deepfake detection, calibrated dual-backbone ensembling, cross-manipulation benchmarking, and Grad-CAM explainability built on FaceForensics++ (FF++ c23).

---

## Architecture

```mermaid
flowchart LR
A["FF++ c23 Videos"] --> B["MediaPipe Face Extraction (scripts/extract_faces.py)"]
B --> C["Video-Level Splits & Transforms (src/data/)"]
C --> D["legacy_xception (299x299)"]
C --> E["efficientnet_b4 (380x380)"]
D --> F["Calibrated Score Fusion (src/models/fusion.py)"]
E --> F
F --> G["Bootstrap & LOCO Benchmarks (src/eval/, scripts/)"]
F --> H["Grad-CAM Heatmaps (pytorch-grad-cam)"]
F --> I["FastAPI Portal & Streamlit Demo (fastapi_app.py / app.py)"]
```

---

## Tech Stack

- **Deep Learning & Backbones:** PyTorch (`torch>=2.0.0`), TorchVision (`torchvision>=0.15.0`), `timm>=0.9.0` (`legacy_xception`, `efficientnet_b4`)
- **Face Detection & Vision:** MediaPipe (`mediapipe>=0.10.0`), OpenCV (`opencv-python>=4.8.0`), Pillow (`Pillow>=9.5.0`), NumPy
- **Explainability:** `pytorch-grad-cam` (`grad-cam>=1.4.0`)
- **Evaluation & Statistics:** `scikit-learn>=1.2.0` (Logistic Regression fusion, ROC-AUC, EER), `pandas>=2.0.0`, `matplotlib>=3.7.0`, empirical bootstrap CIs
- **Serving & Interactive UI:** FastAPI + Uvicorn (`fastapi_app.py`, `templates/`, `static/`), Streamlit (`app.py`)

---

## Evaluation / Benchmarks

All metrics are evaluated on the official FaceForensics++ (FF++ c23) test split ($N = 698$ videos: 140 pristine real, 558 manipulated) with 95% empirical bootstrap confidence intervals (2,000 resamples).

### In-Domain Performance Summary

| Model / Ensemble | Overall AUC (95% CI) | Overall EER (95% CI) |
| :--- | :---: | :---: |
| Legacy Xception (`legacy_xception`, 299x299) | 0.985 (0.976, 0.992) | 0.059 (0.034, 0.079) |
| EfficientNet-B4 (`efficientnet_b4`, 380x380) | 0.983 (0.975, 0.991) | 0.056 (0.036, 0.077) |
| **Probability Average Fusion** | **0.989** (0.981, 0.994) | **0.044** (0.028, 0.063) |
| **Learned Logistic Regression** | 0.987 (0.979, 0.993) | 0.049 (0.029, 0.072) |

- **Paired Bootstrap Hypothesis Testing:** Paired bootstrap testing between Learned Fusion and `legacy_xception` yields $\Delta\text{AUC} = +0.0021$ (95% CI: $[+0.0001, +0.0045]$, 98.35% bootstrap replicates, $p < 0.05$).

### Per-Manipulation & Cross-Manipulation (LOCO) AUC

| Model / Ensemble | Deepfakes (In-Domain) | Face2Face (In-Domain) | FaceSwap (In-Domain) | NeuralTextures (In-Domain) | Mean Held-Out AUC (LOCO) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `legacy_xception` | 0.993 | 0.993 | 0.987 | 0.966 | 0.686 |
| `efficientnet_b4` | 0.992 | 0.991 | 0.988 | 0.963 | 0.733 |
| **Probability Average Fusion** | **0.996** | **0.996** | **0.990** | **0.971** | **0.734** |
| **Learned Logistic Regression** | 0.995 | 0.995 | 0.989 | 0.968 | 0.712 |

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/AdarshVerma21/deepscan-deepfake-detection.git
cd deepscan-deepfake-detection
pip install -r requirements.txt
# Optional: for FastAPI / Streamlit portals
pip install fastapi uvicorn streamlit python-multipart
```

### 2. Run the Interactive Portals

- **FastAPI Forensic Dashboard & REST API:**

```bash
uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` (dashboard), `http://localhost:8000/docs` (OpenAPI Swagger), or `http://localhost:8000/mini-report` (printable report).

- **Streamlit Research Demo:**

```bash
streamlit run app.py
```

### 3. Training & Evaluation Pipeline

```bash
# 1. Extract face crops (10 frames/video, 30% margin)
python scripts/extract_faces.py --input-dir data/ffpp_videos --output-dir data/ffpp_faces --frames-per-video 10 --margin 0.3

# 2. Train backbone (e.g., legacy_xception or efficientnet_b4)
python train.py --model legacy_xception --ffpp-dir data/ffpp_faces --epochs 15 --batch-size 32 --lr 1e-4 --output-dir results/legacy_xception

# 3. Evaluate, calibrate fusion, and test perturbation robustness
python scripts/eval_cross.py --model legacy_xception --checkpoint results/checkpoints/legacy_xception/best_model.pth --save-scores results/scores_legacy_xception.csv
python scripts/run_fusion.py --models legacy_xception efficientnet_b4
python scripts/robustness.py --model legacy_xception --checkpoint results/checkpoints/legacy_xception/best_model.pth

# 4. Generate benchmark tables, figures, and Grad-CAM heatmaps
python scripts/final_report.py --results-dir results --output-dir results/final
python scripts/make_figures.py
python scripts/gradcam.py --model legacy_xception --checkpoint results/checkpoints/legacy_xception/best_model.pth --output-dir results/
```

---

## Repository Structure

```text
deepscan-deepfake-detection/
├── app.py                   # Streamlit interactive deepfake demo
├── fastapi_app.py           # FastAPI forensic dashboard & REST API
├── train.py                 # Model training entrypoint
├── requirements.txt         # Core ML & evaluation dependencies
├── src/
│   ├── data/                # Video-level splits & augmentation pipelines
│   ├── models/              # Score fusion (Probability Average & Logistic Regression)
│   └── eval/                # Metrics, bootstrap CIs, Grad-CAM
├── scripts/                 # Face extraction, LOCO eval, robustness & figure scripts
├── results/                 # Final CSV/MD/TeX tables, summary.json, figures & REPORT.md
├── templates/ & static/     # FastAPI HTML/CSS/JS frontend assets
├── demo_samples/            # Sample media for inference demos
├── paper/                   # Research paper artifacts
└── tests/                   # Test suite
```
