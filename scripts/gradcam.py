#!/usr/bin/env python3
"""
scripts/gradcam.py

Computes and visualizes Grad-CAM heatmaps for trained DeepScan models:
- Picks a fixed set (seed 42) of 4 real test crops and 4 fake test crops per manipulation method
  (Deepfakes, Face2Face, FaceSwap, NeuralTextures), totalling 20 crops (4 real + 16 fake).
- Inspects and hooks the target convolution layer appropriate for each architecture:
  * legacy_xception : [model.conv4] (last SeparableConv2d block before global pooling)
  * efficientnet_b4 : [model.conv_head] (1x1 conv before global pool)
  * convnext_tiny   : [model.stages[-1].blocks[-1].conv_dw] (depthwise conv of last stage block)
- Generates a figure with original crops on top and Grad-CAM overlay below.
- Labels each column with ground truth method and predicted fake probability.
- Saves high-resolution outputs: results/gradcam_<model>.png and results/gradcam_<model>.pdf.
- Works reliably on CPU (and GPU if available).
"""

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
import timm

# Safe import and patch for pytorch_grad_cam on newer python/torch versions
import pytorch_grad_cam
from pytorch_grad_cam import activations_and_gradients
activations_and_gradients.torch = torch

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import (
    DeepFakeDataset,
    make_official_split,
    make_split,
    parse_video_id,
    LABEL_MAP,
)

MODEL_INPUT_SIZES = {
    "legacy_xception": 299,
    "efficientnet_b4": 320,
    "convnext_tiny": 224,
}
VALID_MODELS = list(MODEL_INPUT_SIZES.keys())
MANIPULATION_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute and visualize Grad-CAM heatmaps for DeepScan models on FF++ test split."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=VALID_MODELS,
        help="Model architecture (choices: legacy_xception, efficientnet_b4, convnext_tiny).",
    )
    parser.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        default="results/best_model.pth",
        help="Path to trained model checkpoint.",
    )
    parser.add_argument(
        "--ffpp-dir",
        "--ffpp_dir",
        type=str,
        default="data/ffpp_faces",
        help="Path to FF++ face crops directory.",
    )
    parser.add_argument(
        "--splits-dir",
        "--splits_dir",
        type=str,
        default="data/splits",
        help="Path to splits directory with test.json.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=str,
        default="results",
        help="Directory to save gradcam_<model>.png and .pdf.",
    )
    parser.add_argument(
        "--num-samples-per-class",
        type=int,
        default=4,
        help="Number of samples to visualize per category (default: 4).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to run inference on (default: cpu).",
    )
    return parser.parse_args()


def get_target_layers(model: torch.nn.Module, model_name: str) -> List[torch.nn.Module]:
    """Inspects the model architecture and selects the target convolution layer for Grad-CAM."""
    if model_name == "legacy_xception":
        # In timm's legacy_xception, conv4 is the final separable conv block before global pooling
        target = [model.conv4]
        print(f"Target layer for {model_name}: model.conv4 ({type(model.conv4)})")
        return target
    elif model_name == "efficientnet_b4":
        # In timm's efficientnet, conv_head is the 1x1 conv before global pool
        target = [model.conv_head]
        print(f"Target layer for {model_name}: model.conv_head ({type(model.conv_head)})")
        return target
    elif model_name == "convnext_tiny":
        # In timm's convnext, stages[-1].blocks[-1].conv_dw is the last depthwise conv block
        target = [model.stages[-1].blocks[-1].conv_dw]
        print(f"Target layer for {model_name}: model.stages[-1].blocks[-1].conv_dw ({type(model.stages[-1].blocks[-1].conv_dw)})")
        return target
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def extract_method(video_id: str, label: int = 1) -> str:
    if label == 0 or video_id.startswith("real_") or video_id == "real":
        return "real"
    for known in MANIPULATION_METHODS:
        if video_id.lower().startswith(known.lower()):
            return known
    if "_" in video_id:
        return video_id.split("_")[0]
    return "fake"


def pick_test_crops(
    test_paths: List[str],
    num_per_category: int = 4,
    seed: int = 42,
) -> List[Tuple[str, str, int]]:
    """
    Selects a deterministic sample of test crops:
    4 real crops + 4 fake crops for each manipulation method (Deepfakes, Face2Face, FaceSwap, NeuralTextures).
    Returns list of (crop_path, method, label).
    """
    rng = random.Random(seed)

    categorized: Dict[str, List[Tuple[str, str, int]]] = {
        "real": [],
        "Deepfakes": [],
        "Face2Face": [],
        "FaceSwap": [],
        "NeuralTextures": [],
    }

    for p in sorted(test_paths):
        fname = Path(p).name
        vid = parse_video_id(fname)
        is_real = vid.startswith("real_") or vid == "real" or "real" in Path(p).parts
        label = 0 if is_real else 1
        method = extract_method(vid, label)
        if method in categorized:
            categorized[method].append((p, method, label))

    selected: List[Tuple[str, str, int]] = []
    # Real first
    real_pool = categorized["real"]
    if len(real_pool) < num_per_category:
        selected.extend(real_pool)
    else:
        indices = rng.sample(range(len(real_pool)), num_per_category)
        indices.sort()
        selected.extend([real_pool[i] for i in indices])

    # Each fake manipulation method
    for m in MANIPULATION_METHODS:
        fake_pool = categorized[m]
        if len(fake_pool) < num_per_category:
            selected.extend(fake_pool)
        else:
            indices = rng.sample(range(len(fake_pool)), num_per_category)
            indices.sort()
            selected.extend([fake_pool[i] for i in indices])

    return selected


def load_checkpoint_model(checkpoint_path: str, model_name: Optional[str] = None, device_str: str = "cpu"):
    device = torch.device(device_str)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    inferred_model = ckpt.get("model", None)

    selected_model = model_name or inferred_model or "legacy_xception"
    if selected_model not in VALID_MODELS:
        raise ValueError(f"Unsupported model: {selected_model}")

    model = timm.create_model(selected_model, pretrained=False, num_classes=1)

    clean_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            clean_dict[k[7:]] = v
        else:
            clean_dict[k] = v

    model.load_state_dict(clean_dict, strict=True)
    model.to(device)
    model.eval()

    return model, selected_model, device


def main():
    args = parse_args()

    print("=" * 80)
    print(" DeepScan: Grad-CAM Explainability & Visual Attribution")
    print("=" * 80)

    model, model_name, device = load_checkpoint_model(
        args.checkpoint, model_name=args.model, device_str=args.device
    )
    input_size = MODEL_INPUT_SIZES[model_name]
    print(f"Loaded Checkpoint: {args.checkpoint}")
    print(f"Model            : {model_name} (input_size={input_size})")
    print(f"Execution Device : {device}")

    # Inspect and select target layer
    target_layers = get_target_layers(model, model_name)

    # Load test split
    if os.path.isdir(args.splits_dir) and (Path(args.splits_dir) / "test.json").is_file():
        print(f"Loading official test split from {args.splits_dir}...")
        _, _, test_ds = make_official_split(
            args.ffpp_dir, splits_dir=args.splits_dir, image_size=input_size
        )
        test_paths = [s[0] for s in test_ds.samples]
    else:
        print("Official splits not found. Using make_split()...")
        _, _, test_ds = make_split(args.ffpp_dir, image_size=input_size)
        test_paths = [s[0] for s in test_ds.samples]

    print(f"Test pool size: {len(test_paths)} crops.")

    # Pick samples: 4 real + 4 for each of the 4 fake methods = 20 samples
    selected_samples = pick_test_crops(
        test_paths, num_per_category=args.num_samples_per_class, seed=42
    )
    print(f"Selected {len(selected_samples)} test samples for Grad-CAM visualization:")
    counts = {}
    for _, meth, _ in selected_samples:
        counts[meth] = counts.get(meth, 0) + 1
    for meth, cnt in counts.items():
        print(f"  - {meth:<15}: {cnt} samples")

    # Transform pipeline
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]
    preprocess_tensor = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std),
    ])

    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(0)]

    original_images_np = []
    overlay_images_np = []
    predictions = []
    labels_info = []

    for crop_path, method, true_label in selected_samples:
        pil_img = Image.open(crop_path).convert("RGB")
        resized_pil = pil_img.resize((input_size, input_size), Image.BILINEAR)
        rgb_img_float = np.float32(resized_pil) / 255.0

        input_tensor = preprocess_tensor(pil_img).unsqueeze(0).to(device)

        # Forward pass for prediction score
        with torch.no_grad():
            logit = model(input_tensor).squeeze()
            prob = torch.sigmoid(logit).item()

        # Compute Grad-CAM
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]

        # Overlay heatmap on original image
        visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)

        original_images_np.append(rgb_img_float)
        overlay_images_np.append(visualization)
        predictions.append(prob)
        labels_info.append((method, true_label, Path(crop_path).name))

    # Clean up CAM hooks
    del cam

    # Build Visualization Grid: 2 rows (Top: Original, Bottom: Grad-CAM Overlay)
    n_cols = len(selected_samples)
    fig_width = max(16, n_cols * 2.2)
    fig_height = 5.5

    fig, axes = plt.subplots(2, n_cols, figsize=(fig_width, fig_height))
    if n_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    plt.subplots_adjust(wspace=0.08, hspace=0.15, top=0.88, bottom=0.05, left=0.03, right=0.97)

    for col in range(n_cols):
        method, true_label, fname = labels_info[col]
        pred_prob = predictions[col]

        # Top row: Original crop
        axes[0, col].imshow(original_images_np[col])
        axes[0, col].axis("off")
        label_color = "darkgreen" if method == "real" else "firebrick"
        axes[0, col].set_title(
            f"{method}\nTrue: {'Fake' if true_label == 1 else 'Real'}",
            fontsize=9,
            fontweight="bold",
            color=label_color,
        )

        # Bottom row: Grad-CAM heatmap overlay
        axes[1, col].imshow(overlay_images_np[col])
        axes[1, col].axis("off")
        pred_color = "red" if pred_prob >= 0.5 else "green"
        axes[1, col].set_title(
            f"P(Fake): {pred_prob:.3f}",
            fontsize=9,
            fontweight="bold",
            color=pred_color,
        )

    # Row labels on the leftmost side
    axes[0, 0].text(
        -0.2, 0.5, "Original",
        transform=axes[0, 0].transAxes,
        va="center", ha="right",
        rotation=90, fontsize=11, fontweight="bold"
    )
    axes[1, 0].text(
        -0.2, 0.5, "Grad-CAM",
        transform=axes[1, 0].transAxes,
        va="center", ha="right",
        rotation=90, fontsize=11, fontweight="bold"
    )

    fig.suptitle(
        f"DeepScan Grad-CAM Explainability | Model: {model_name} | Target Layer: {target_layers[0].__class__.__name__}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    png_path = Path(args.output_dir) / f"gradcam_{model_name}.png"
    pdf_path = Path(args.output_dir) / f"gradcam_{model_name}.pdf"

    plt.savefig(str(png_path), dpi=300, bbox_inches="tight")
    plt.savefig(str(pdf_path), bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 80)
    print(f"Grad-CAM generation complete for {model_name}!")
    print(f"Saved PNG figure: {png_path}")
    print(f"Saved PDF figure: {pdf_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
