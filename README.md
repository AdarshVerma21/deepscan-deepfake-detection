# DeepScan: Deepfake Detection & Generalization Framework

DeepScan is an end-to-end deepfake detection and evaluation framework built on FaceForensics++ (FF++ c23). It provides modular pipelines for automated face extraction, leakage-free video-level dataset splitting, dual convolutional backbones (`legacy_xception` and `efficientnet_b4`), calibrated score fusion, rigorous statistical hypothesis testing, leave-one-out cross-manipulation transfer evaluation, visual perturbation robustness benchmarks, and Grad-CAM interpretability.

---

## 1. Key Evaluation Results

All metrics are evaluated on the official FaceForensics++ test split ($N = 698$ videos: 140 pristine real videos, 558 manipulated videos) with 95% empirical bootstrap confidence intervals (2,000 resamples).

### In-Domain Performance Summary

| Model / Ensemble | Overall AUC (95% CI) | Overall EER (95% CI) | Deepfakes AUC | Face2Face AUC | FaceSwap AUC | NeuralTextures AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **legacy_xception** (299×299) | 0.985 (0.976, 0.992) | 0.059 (0.034, 0.079) | 0.993 | 0.993 | 0.987 | 0.966 |
| **efficientnet_b4** (380×380) | 0.983 (0.975, 0.991) | 0.056 (0.036, 0.077) | 0.992 | 0.991 | 0.988 | 0.963 |
| **Probability Average Fusion** | **0.989** (0.981, 0.994) | **0.044** (0.028, 0.063) | **0.996** | **0.996** | **0.990** | **0.971** |
| **Learned Logistic Regression** | 0.987 (0.979, 0.993) | 0.049 (0.029, 0.072) | 0.995 | 0.995 | 0.989 | 0.968 |

- **Statistical Significance:** Paired bootstrap test between Learned Fusion and the best single model (`legacy_xception`) yields $\Delta\text{AUC} = +0.0021$ with 95% CI of $[+0.0001, +0.0045]$ ($98.35\%$ bootstrap fraction fusion better). The interval strictly excludes zero, statistically confirming the ensembling advantage.

### Cross-Manipulation Generalization (LOCO)

| Model / Ensemble | NeuralTextures (Held-Out) | Deepfakes (Held-Out) | FaceSwap (Held-Out) | Face2Face (Held-Out) | Mean Held-Out AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **legacy_xception** | 0.645 | 0.916 | 0.414 | 0.768 | 0.686 |
| **efficientnet_b4** | 0.734 | 0.921 | **0.477** | 0.803 | **0.733** |
| **Probability Average** | **0.738** | **0.938** | 0.456 | **0.805** | **0.734** |
| **Learned Logistic Regression** | 0.692 | 0.934 | 0.420 | 0.803 | 0.712 |

---

## 2. Repository Layout

```text
deepscan/
├── data/
│   ├── ffpp_faces/                   # 30% margin face crops (real/ and fake/)
│   └── splits/                        # Leakage-free train/val/test splits (official FF++)
├── src/
│   ├── data/
│   │   ├── dataset.py                # PyTorch Dataset, official splits, normalization
│   │   └── transforms.py             # Dual augmentation pipelines & perturbation transforms
│   ├── models/
│   │   ├── xception.py               # Legacy modified Xception backbone
│   │   ├── efficientnet.py           # EfficientNet-B4 backbone
│   │   └── fusion.py                 # Probability Average & Logistic Regression fusion
│   └── eval/
│       ├── metrics.py                # Video-level AUC, EER, Accuracy, slice evaluation
│       ├── bootstrap.py              # Empirical bootstrap CIs & paired hypothesis tests
│       └── gradcam.py                # Grad-CAM class activation maps
├── scripts/
│   ├── extract_faces.py              # MediaPipe face extraction
│   ├── train.py                      # Multi-epoch training with mixed precision
│   ├── eval_cross.py                 # Cross-manipulation hold-out evaluation
│   ├── robustness.py                 # 9 visual perturbation benchmarks
│   ├── run_fusion.py                 # In-domain score fusion calibration
│   ├── run_fusion_robust.py          # Multi-condition robustness fusion benchmark
│   ├── final_report.py               # Exports CSV, Markdown, LaTeX tables & summary.json
│   └── make_figures.py               # Plots publication figures in PDF and PNG (300 DPI)
├── results/
│   ├── final/
│   │   ├── main_table.{csv,md,tex}   # In-domain benchmark table
│   │   ├── holdout_table.{csv,md,tex}# LOCO cross-manipulation table
│   │   ├── robustness_table.{csv,md,tex} # Perturbation robustness table
│   │   ├── summary.json              # Machine-readable evaluation metrics
│   │   ├── fig_main_benchmark.pdf    # Figure 1: In-domain benchmark with CIs
│   │   ├── fig_holdout_generalization.pdf # Figure 2: Cross-manipulation transfer
│   │   ├── fig_robustness_curves.pdf # Figure 3: Robustness degradation curves
│   │   └── REPORT.md                 # Comprehensive publication-grade evaluation report
│   ├── gradcam_legacy_xception.{png,pdf}
│   └── gradcam_efficientnet_b4.{png,pdf}
├── requirements.txt
└── README.md
```

---

## 3. Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/adarshverma21/deepscan.git
   cd deepscan
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 4. Usage Guide

### Face Extraction
Extract 10 face crops per video with a 30% bounding-box expansion margin:
```bash
python scripts/extract_faces.py --input-dir data/ffpp_videos --output-dir data/ffpp_faces --frames-per-video 10 --margin 0.3
```

### Model Training
Train `legacy_xception` or `efficientnet_b4` with mixed precision:
```bash
python scripts/train.py --model legacy_xception --ffpp-dir data/ffpp_faces --epochs 15 --batch-size 32 --lr 1e-4 --output-dir results/legacy_xception
```

### Evaluation & Calibration
1. **Evaluate single model on in-domain test split:**
   ```bash
   python scripts/eval_cross.py --model legacy_xception --checkpoint results/checkpoints/legacy_xception/best_model.pth --save-scores results/scores_legacy_xception.csv
   ```

2. **Calibrate and evaluate ensemble fusion:**
   ```bash
   python scripts/run_fusion.py --models legacy_xception efficientnet_b4
   ```

3. **Run visual perturbation robustness:**
   ```bash
   python scripts/robustness.py --model legacy_xception --checkpoint results/checkpoints/legacy_xception/best_model.pth
   ```

4. **Generate all final benchmark tables & publication figures:**
   ```bash
   python scripts/final_report.py --results-dir results --output-dir results/final
   python scripts/make_figures.py
   ```

### Interactive FastAPI Forensic Dashboard & REST API
Launch the production web portal with real-time Grad-CAM, stress-testing, and raw JSON inspection:
```bash
uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
```
- Open [http://localhost:8000](http://localhost:8000) in your browser.
- Interactive OpenAPI Swagger documentation available at [http://localhost:8000/docs](http://localhost:8000/docs).
- Printable B.Tech project report available at [http://localhost:8000/mini-report](http://localhost:8000/mini-report).

### Explainability (Grad-CAM)
Generate class activation maps comparing pristine real vs. manipulated faces:
```bash
python scripts/gradcam.py --model legacy_xception --checkpoint results/checkpoints/legacy_xception/best_model.pth --output-dir results/
```

---

## 5. Citation & License

This project is licensed under the MIT License. Built for rigorous academic benchmarks on deepfake detection generalization and robustness.
