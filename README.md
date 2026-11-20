# DeepScan: Deepfake Detection Pipeline

DeepScan is a modular PyTorch-based framework for deepfake detection, focusing on the FaceForensics++ (FF++) dataset. It provides end-to-end capabilities including automated face extraction with MediaPipe, leakage-free video-level dataset splitting, robust data augmentation, model training, and explainability (Grad-CAM).

---

## 📁 Repository Structure

```text
deepscan/
├── data/                      # Raw videos and processed face crops
│   ├── ffpp_videos/           # Input FF++ videos (or raw dataset)
│   └── ffpp_faces/            # Extracted 30% margin face crops
│       ├── real/              # <video>_<frame>.jpg
│       └── fake/              # <video>_<frame>.jpg
├── scripts/
│   └── extract_faces.py       # MediaPipe face extraction script
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py         # PyTorch Dataset, [-1, 1] normalization, make_split()
│   ├── models/                # Detection backbones (e.g. Xception, EfficientNet)
│   │   └── __init__.py
│   └── eval/                  # Metrics, video aggregation, Grad-CAM visualization
│       └── __init__.py
├── results/                   # Evaluation logs, metrics, Grad-CAM maps
├── requirements.txt           # Project dependencies
└── README.md
```

---

## 🛠️ Installation

1. **Clone or navigate to the repository:**
   ```bash
   cd deepscan
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

Dependencies included in `requirements.txt`:
- `torch`, `torchvision`: Core PyTorch deep learning framework.
- `timm`: Pretrained computer vision backbones.
- `scikit-learn`: Metrics, evaluation, and data partitioning.
- `opencv-python`: Video decoding and frame processing.
- `mediapipe`: Face detection for accurate face bounding boxes.
- `tqdm`: Visual progress bars for batch processing.
- `pandas`: Metadata manipulation and export.
- `pytorch-grad-cam`: Model explainability and attention visualization.

---

## 🎬 1. Face Extraction (`scripts/extract_faces.py`)

Extracts face crops from FaceForensics++ videos:
- Samples **every 10th frame** (`--step 10`).
- Uses **MediaPipe Face Detection** to locate faces in each frame.
- Expands bounding boxes by **30% margin** (`--margin 0.30`) to capture the entire facial contour, forehead, and chin.
- Saves crops to `data/ffpp_faces/{real,fake}/<video>_<frame>.jpg`.

### Usage

```bash
# Standard run pointing to video directory
python scripts/extract_faces.py --input_dir data/ffpp_videos --output_dir data/ffpp_faces

# Explicitly specifying real and fake source directories:
python scripts/extract_faces.py \
    --real_dir path/to/original_sequences/youtube/c23/videos \
    --fake_dir path/to/manipulated_sequences/Deepfakes/c23/videos \
    --output_dir data/ffpp_faces \
    --step 10 \
    --margin 0.30
```

### CLI Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--input_dir` | `str` | `data/ffpp_videos` | Root directory to scan for videos (supports FF++ directory hierarchy) |
| `--real_dir` | `str` | `None` | Optional explicit path for original/real videos |
| `--fake_dir` | `str` | `None` | Optional explicit path for manipulated/fake videos |
| `--output_dir` | `str` | `data/ffpp_faces` | Destination directory for cropped face images |
| `--step` | `int` | `10` | Frame stride (samples every N-th frame) |
| `--margin` | `float` | `0.30` | Margin ratio around the bounding box (30%) |
| `--min_confidence` | `float` | `0.50` | MediaPipe face detection confidence threshold |
| `--model_selection` | `int` | `0` | 0 for close-range (<2m), 1 for full-range (<=5m) |
| `--max_videos` | `int` | `None` | Process up to N videos per class (helpful for quick testing) |

---

## 📊 2. Dataset & Video-Level Splitting (`src/data/dataset.py`)

The dataset module provides:
1. **`DeepFakeDataset`**: PyTorch `Dataset` that yields `(image, label, video_id)`:
   - `image`: FloatTensor of shape `(3, 299, 299)`.
   - `label`: `0` for real, `1` for fake.
   - `video_id`: Source video identifier (`str`).
2. **Normalization to `[-1, 1]`**:
   - `(x - 0.5) / 0.5` transforms `[0.0, 1.0]` into `[-1.0, 1.0]` (standard for models such as Xception).
3. **Data Augmentations for Train Only**:
   - `RandomHorizontalFlip(p=0.5)`
   - `RandomRotation(degrees=10)`
   - `ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)`
   - *Validation & Test splits use strictly deterministic resize and normalization (no augmentations).*
4. **`make_split()` (70 / 15 / 15)**:
   - Splits by **unique VIDEO ID** (not individual frames).
   - Prevents data leakage between train, validation, and test sets.

### Python Quickstart

```python
from src.data import make_split, create_dataloaders

# 1. Create 70/15/15 splits partitioned strictly by video
train_ds, val_ds, test_ds = make_split(
    data_dir="data/ffpp_faces",
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42,
    image_size=299
)

# 2. Inspect split statistics
print("Train split:", train_ds.summary())
print("Val split:  ", val_ds.summary())
print("Test split: ", test_ds.summary())

# 3. Create PyTorch DataLoaders
train_loader, val_loader, test_loader = create_dataloaders(
    train_ds, val_ds, test_ds,
    batch_size=32,
    num_workers=4
)

# 4. Iterate over a batch
for images, labels, video_ids in train_loader:
    # images shape: [32, 3, 299, 299], values in [-1.0, 1.0]
    # labels shape: [32] (0 = real, 1 = fake)
    # video_ids: tuple of strings of length 32
    print("Batch images:", images.shape, "Range:", (images.min().item(), images.max().item()))
    print("Batch labels:", labels[:5])
    print("Video IDs:   ", video_ids[:5])
    break
```

---

## 🛡️ Anti-Leakage Guarantee

In deepfake detection, randomly splitting frame images leaks identical identities, lighting conditions, and scene backgrounds between training and evaluation splits, leading to artificially inflated test metrics. 

`DeepScan` groups all frames `<video>_<frame>.jpg` by their unique `<video>` prefix and partitions the video IDs into train, validation, and test buckets. All frames derived from a given video remain exclusively inside that video's designated split.
