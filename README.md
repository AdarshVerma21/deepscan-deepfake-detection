# DeepScan

### Deepfake detection, ensemble fusion, generalization benchmarking, and forensic explainability

[![CI](https://github.com/AdarshVerma21/deepscan-deepfake-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/AdarshVerma21/deepscan-deepfake-detection/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-research-lightgrey.svg)](#license)

DeepScan is an end-to-end research framework for detecting manipulated faces. It combines two independently trained PyTorch backbones, calibrates and ensembles their video-level scores, measures cross-manipulation generalization, tests robustness to common visual perturbations, and provides Grad-CAM explanations through interactive web portals.

> **Scope:** DeepScan is a research and educational system, not an evidence-grade forensic decision service. Predictions should always be combined with expert review and external evidence.

## Highlights

- **Dual-backbone ensemble:** Legacy Xception (299 x 299) and EfficientNet-B4 (320 x 320)
- **Two fusion strategies:** probability averaging and validation-fitted logistic regression
- **FaceForensics++ c23 benchmarking:** official split, per-manipulation results, and video-level aggregation
- **Generalization testing:** leave-one-manipulation-out (LOCO) evaluation
- **Robustness stress testing:** JPEG compression, blur, noise, and downscaling
- **Explainability:** Grad-CAM overlays for both model backbones
- **Two interfaces:** FastAPI forensic dashboard with REST endpoints and a Streamlit research demo
- **Reproducible reporting:** JSON, CSV, Markdown, LaTeX, and publication-ready figures

## System Overview

```mermaid
flowchart LR
    A[FaceForensics++ c23 videos] --> B[Face extraction and crops]
    B --> C[Official train / validation / test splits]
    C --> D[Legacy Xception]
    C --> E[EfficientNet-B4]
    D --> F[Video-level scores]
    E --> F
    F --> G[Probability average]
    F --> H[Logistic regression fusion]
    F --> I[Bootstrap and LOCO evaluation]
    F --> J[Robustness tests]
    F --> K[Grad-CAM]
    G --> L[FastAPI portal]
    H --> L
    K --> L
    F --> M[Streamlit demo]
```

## Benchmark Results

The primary benchmark uses $N = 698$ FaceForensics++ c23 test videos: 140 pristine real videos and 558 manipulated videos. Uncertainty is reported with 95% empirical bootstrap confidence intervals from 2,000 resamples.

### Main in-domain benchmark

| Model / method | Overall AUC | Overall EER | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---:|---:|---:|---:|---:|---:|
| Legacy Xception | **0.985** (0.976–0.992) | 0.059 (0.034–0.079) | 0.993 | 0.993 | 0.987 | 0.966 |
| EfficientNet-B4 | 0.983 (0.975–0.991) | 0.056 (0.036–0.077) | 0.992 | 0.991 | 0.988 | 0.963 |
| **Probability average** | **0.989** (0.981–0.994) | **0.044** (0.028–0.063) | **0.996** | **0.996** | **0.990** | **0.971** |
| Logistic regression | 0.987 (0.979–0.993) | 0.049 (0.029–0.072) | 0.995 | 0.995 | 0.989 | 0.968 |

A paired bootstrap comparison found a mean AUC improvement of **+0.0021** for probability-average fusion over the best individual model, with a 95% CI of **[+0.0001, +0.0045]**.

### Cross-manipulation held-out AUC

| Held-out manipulation | Legacy Xception | EfficientNet-B4 | Average fusion |
|---|---:|---:|---:|
| Deepfakes | 0.916 | 0.921 | **0.938** |
| Face2Face | 0.768 | 0.803 | **0.805** |
| FaceSwap | 0.414 | **0.477** | 0.456 |
| NeuralTextures | 0.645 | 0.734 | **0.738** |

Complete generated tables and figures are available in [`results/final/`](results/final/).

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/AdarshVerma21/deepscan-deepfake-detection.git
cd deepscan-deepfake-detection
```

Python 3.11 is used by the repository CI workflow.

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the web interfaces, install the serving dependencies:

```bash
python -m pip install fastapi uvicorn streamlit python-multipart
```

CUDA-enabled PyTorch installations may require installing the appropriate PyTorch build for your operating system and GPU driver.

## Run the Interfaces

### FastAPI forensic dashboard

```bash
uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
```

- Dashboard: <http://localhost:8000/>
- API documentation: <http://localhost:8000/docs>
- Mini report: <http://localhost:8000/mini-report>
- Health endpoint: <http://localhost:8000/api/health>

The FastAPI app loads checkpoints from `results/checkpoints/<model>/best_model.pth` when available.

### Streamlit research demo

```bash
streamlit run app.py
```

The demo is intended for local use and includes upload, perturbation, benchmark, and Grad-CAM workflows.

## Training and Evaluation Pipeline

### Prepare FaceForensics++ crops

Place the dataset using the directory layout expected by `scripts/extract_faces.py`, or provide explicit real and fake directories. The extractor downloads a BlazeFace model when needed.

```bash
python scripts/extract_faces.py \
  --input_dir data/ffpp_videos \
  --output_dir data/ffpp_faces \
  --resume
```

For an explicit source layout:

```bash
python scripts/extract_faces.py \
  --real_dir /path/to/original_sequences/youtube/c23/videos \
  --fake_dir /path/to/manipulated_sequences \
  --output_dir data/ffpp_faces \
  --resume
```

By default, extraction uses 32 evenly sampled frames for real videos and 8 for fake videos.

### Train a backbone

```bash
python train.py \
  --model legacy_xception \
  --data-dir data/ffpp_faces \
  --epochs 15 \
  --batch-size 32 \
  --lr 1e-4 \
  --save-dir results/checkpoints/legacy_xception
```

To train EfficientNet-B4:

```bash
python train.py \
  --model efficientnet_b4 \
  --data-dir data/ffpp_faces \
  --epochs 15 \
  --batch-size 32 \
  --lr 1e-4 \
  --save-dir results/checkpoints/efficientnet_b4
```

Checkpoints are saved as `best_model.pth` and `last.pth`. Training supports AMP on CUDA, official or random splits, resume support, and leave-one-manipulation-out experiments.

### Evaluate and fuse predictions

```bash
python scripts/eval_cross.py \
  --model legacy_xception \
  --checkpoint results/checkpoints/legacy_xception/best_model.pth \
  --ffpp-dir data/ffpp_faces \
  --save-scores results/scores_legacy_xception.csv \
  --output-json results/cross_legacy_xception.json

python scripts/eval_cross.py \
  --model efficientnet_b4 \
  --checkpoint results/checkpoints/efficientnet_b4/best_model.pth \
  --ffpp-dir data/ffpp_faces \
  --save-scores results/scores_efficientnet_b4.csv \
  --output-json results/cross_efficientnet_b4.json
```

The fusion script consumes per-video score CSV files:

```bash
python scripts/run_fusion.py \
  results/scores_legacy_xception.csv \
  results/scores_efficientnet_b4.csv \
  --model-names legacy_xception efficientnet_b4 \
  --output-json results/fusion.json
```

### Run robustness, reporting, and explainability

```bash
python scripts/robustness.py \
  --model legacy_xception \
  --checkpoint results/checkpoints/legacy_xception/best_model.pth

python scripts/final_report.py --n-bootstraps 2000
python scripts/make_figures.py

python scripts/gradcam.py \
  --model legacy_xception \
  --checkpoint results/checkpoints/legacy_xception/best_model.pth \
  --output_dir results/gradcam
```

## Repository Layout

```text
.
├── app.py                  # Streamlit research demo
├── fastapi_app.py          # FastAPI dashboard and REST API
├── train.py                # Backbone training entry point
├── requirements.txt        # Core ML and evaluation dependencies
├── src/
│   ├── data/               # Datasets, transforms, and official splits
│   ├── models/             # Probability and logistic-regression fusion
│   └── eval/               # Metrics, bootstrap confidence intervals
├── scripts/
│   ├── extract_faces.py    # MediaPipe face-crop extraction
│   ├── eval_cross.py       # In-domain and cross-dataset evaluation
│   ├── robustness.py       # Perturbation stress testing
│   ├── run_fusion.py       # Ensemble score fusion
│   ├── gradcam.py          # Explainability heatmaps
│   └── final_report.py     # Generated benchmark tables
├── data/                   # Dataset roots and official split files
├── demo_samples/           # Local images for interface demos
├── results/final/          # Generated benchmark reports and figures
├── paper/                  # Academic report source artifacts
└── tests/                  # Dataset and evaluation smoke tests
```

## Testing

Run the test suite from the repository root:

```bash
python -m pytest -q
```

The syntax and lint workflow is defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Dataset and Ethics

DeepScan expects FaceForensics++ data that must be obtained under the dataset owner's terms. Do not redistribute licensed dataset videos or generated face crops. The interface can help inspect model behavior, but output probabilities do not establish whether media is authentic or manipulated.

Face detection, model confidence, and ensemble predictions can exhibit dataset, compression, demographic, or environmental bias. Evaluate any deployment on representative, independently sourced data and keep a human in the decision loop.

## License

No repository-level license file is currently included. Use and redistribute the code only in accordance with the repository owner's terms and applicable component licenses.
