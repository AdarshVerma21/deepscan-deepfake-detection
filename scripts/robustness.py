#!/usr/bin/env python3
"""
scripts/robustness.py

Evaluates a trained DeepScan checkpoint on the FaceForensics++ official TEST split
under various visual perturbations:
- clean: unperturbed images
- jpeg_q90: JPEG compression at quality 90
- jpeg_q50: JPEG compression at quality 50
- jpeg_q30: JPEG compression at quality 30
- gaussian_blur_sigma1: Gaussian blur with radius/sigma 1.0
- gaussian_blur_sigma2: Gaussian blur with radius/sigma 2.0
- gaussian_noise_std0.02: Additive Gaussian noise with std 0.02 on [0, 1]
- gaussian_noise_std0.05: Additive Gaussian noise with std 0.05 on [0, 1]
- downscale_x2: Downscaled by 2x and upscaled back to original dimensions

Produces:
1. One summary JSON: results/robustness_<model>.json
2. Per condition score CSVs: results/robust_scores/<model>_<condition>.csv
   Columns: split, video_id, method, label, score
"""

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader
from torchvision import transforms
import timm

# Ensure repo root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import (
    DeepFakeDataset,
    make_split,
    make_official_split,
    get_transforms,
    parse_video_id,
    LABEL_MAP,
)
from src.eval.metrics import evaluate_loader, report

MODEL_INPUT_SIZES = {
    "legacy_xception": 299,
    "efficientnet_b4": 320,
    "convnext_tiny": 224,
}
VALID_MODELS = list(MODEL_INPUT_SIZES.keys())
VALID_HOLD_OUT = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "none"]

PERTURBATION_CONDITIONS = [
    "clean",
    "jpeg_q90",
    "jpeg_q50",
    "jpeg_q30",
    "gaussian_blur_sigma1",
    "gaussian_blur_sigma2",
    "gaussian_noise_std0.02",
    "gaussian_noise_std0.05",
    "downscale_x2",
]


def apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def apply_gaussian_blur(img: Image.Image, sigma: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def apply_gaussian_noise(img: Image.Image, std: float, seed: int = 42) -> Image.Image:
    arr = np.array(img, dtype=np.float32) / 255.0
    rng = np.random.RandomState(seed)
    noise = rng.normal(loc=0.0, scale=std, size=arr.shape).astype(np.float32)
    noisy_arr = np.clip(arr + noise, 0.0, 1.0)
    return Image.fromarray((noisy_arr * 255.0).astype(np.uint8))


def apply_downscale(img: Image.Image, scale: int = 2) -> Image.Image:
    orig_w, orig_h = img.size
    down_w = max(1, orig_w // scale)
    down_h = max(1, orig_h // scale)
    down = img.resize((down_w, down_h), resample=Image.BILINEAR)
    return down.resize((orig_w, orig_h), resample=Image.BILINEAR)


def get_perturbation_fn(condition: str) -> Optional[Callable[[Image.Image], Image.Image]]:
    if condition == "clean":
        return None
    elif condition == "jpeg_q90":
        return lambda img: apply_jpeg(img, quality=90)
    elif condition == "jpeg_q50":
        return lambda img: apply_jpeg(img, quality=50)
    elif condition == "jpeg_q30":
        return lambda img: apply_jpeg(img, quality=30)
    elif condition == "gaussian_blur_sigma1":
        return lambda img: apply_gaussian_blur(img, sigma=1.0)
    elif condition == "gaussian_blur_sigma2":
        return lambda img: apply_gaussian_blur(img, sigma=2.0)
    elif condition == "gaussian_noise_std0.02":
        return lambda img: apply_gaussian_noise(img, std=0.02, seed=42)
    elif condition == "gaussian_noise_std0.05":
        return lambda img: apply_gaussian_noise(img, std=0.05, seed=42)
    elif condition == "downscale_x2":
        return lambda img: apply_downscale(img, scale=2)
    else:
        raise ValueError(f"Unknown perturbation condition: {condition}")


class PerturbedTransform:
    """Applies a PIL image perturbation before running the standard PyTorch transform."""

    def __init__(self, base_transform: Callable, perturb_fn: Optional[Callable[[Image.Image], Image.Image]]):
        self.base_transform = base_transform
        self.perturb_fn = perturb_fn

    def __call__(self, img: Image.Image):
        if self.perturb_fn is not None:
            img = self.perturb_fn(img)
        return self.base_transform(img)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DeepScan checkpoint robustness under visual perturbations."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=VALID_MODELS,
        help="Model architecture via timm (choices: legacy_xception, efficientnet_b4, convnext_tiny).",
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
        help="Path to directory containing train.json, val.json, test.json.",
    )
    parser.add_argument(
        "--hold-out-method",
        "--hold_out_method",
        type=str,
        default=None,
        choices=VALID_HOLD_OUT,
        help="Held out method during training (default: infer from checkpoint or none).",
    )
    parser.add_argument(
        "--output-json",
        "--output_json",
        type=str,
        default=None,
        help="Path to save evaluation summary JSON (default: results/robustness_<model>.json).",
    )
    parser.add_argument(
        "--save-scores-dir",
        "--save_scores_dir",
        type=str,
        default="results/robust_scores",
        help="Directory to save per-condition score CSVs.",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for DataLoader.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker count.",
    )
    return parser.parse_args()


def load_model_from_checkpoint(checkpoint_path: str, model_name: Optional[str] = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))

    inferred_model = ckpt.get("model", None)
    inferred_hold_out = ckpt.get("hold_out_method", None)

    selected_model = model_name or inferred_model or "legacy_xception"
    if selected_model not in VALID_MODELS:
        raise ValueError(f"Unrecognized model '{selected_model}'. Must be one of {VALID_MODELS}.")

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

    return model, selected_model, inferred_hold_out, device


def compute_video_scores(model, loader: DataLoader, device: torch.device):
    model.eval()
    frame_probs = []
    frame_labels = []
    video_ids = []

    with torch.no_grad():
        for images, labels, vids in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images).squeeze(-1)
            probs = torch.sigmoid(logits).cpu().numpy().tolist()

            if isinstance(probs, float):
                probs = [probs]

            frame_probs.extend(probs)
            frame_labels.extend(labels.tolist())
            video_ids.extend(vids)

    # Aggregate frame probabilities to video-level mean
    video_map = {}
    for prob, label, vid in zip(frame_probs, frame_labels, video_ids):
        if vid not in video_map:
            video_map[vid] = {"probs": [], "label": int(label)}
        video_map[vid]["probs"].append(float(prob))

    vids_sorted = sorted(video_map.keys())
    y_true = np.array([video_map[v]["label"] for v in vids_sorted], dtype=int)
    y_score = np.array([float(np.mean(video_map[v]["probs"])) for v in vids_sorted], dtype=float)

    return vids_sorted, y_true, y_score


def extract_method(video_id: str, label: int) -> str:
    if label == 0 or video_id.startswith("real_") or video_id == "real":
        return "real"
    for known in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
        if video_id.lower().startswith(known.lower()):
            return known
    if "_" in video_id:
        return video_id.split("_")[0]
    return "fake"


def evaluate_slices(vids: List[str], y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, dict]:
    results = {}
    # Overall
    overall_rep = report(y_score, y_true)
    overall_rep["total_videos"] = len(vids)
    overall_rep["real_videos"] = int(np.sum(y_true == 0))
    overall_rep["fake_videos"] = int(np.sum(y_true == 1))
    results["overall"] = overall_rep

    # Per method slices: real test videos vs that method's fake test videos
    methods = [extract_method(v, int(lbl)) for v, lbl in zip(vids, y_true)]
    real_indices = [i for i, m in enumerate(methods) if m == "real"]
    all_methods = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]

    per_method = {}
    for m in all_methods:
        fake_indices = [i for i, meth in enumerate(methods) if meth == m]
        if len(fake_indices) == 0 or len(real_indices) == 0:
            continue
        slice_idx = real_indices + fake_indices
        s_true = y_true[slice_idx]
        s_score = y_score[slice_idx]

        m_rep = report(s_score, s_true)
        m_rep["total_videos"] = len(slice_idx)
        m_rep["real_videos"] = len(real_indices)
        m_rep["fake_videos"] = len(fake_indices)
        per_method[m] = m_rep

    results["per_method"] = per_method
    return results


def save_condition_scores_csv(
    csv_path: str,
    vids: List[str],
    y_true: np.ndarray,
    y_score: np.ndarray,
    split_name: str = "test",
):
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "video_id", "method", "label", "score"])
        for vid, label, score in zip(vids, y_true, y_score):
            method = extract_method(vid, int(label))
            writer.writerow([split_name, vid, method, int(label), f"{score:.6f}"])


def main():
    args = parse_args()

    print("=" * 80)
    print(" DeepScan: Model Robustness & Perturbation Benchmark")
    print("=" * 80)

    # 1. Load model and checkpoint
    model, model_name, ckpt_hold_out, device = load_model_from_checkpoint(
        args.checkpoint, model_name=args.model
    )
    hold_out_method = args.hold_out_method or ckpt_hold_out or "none"

    input_size = MODEL_INPUT_SIZES[model_name]
    print(f"Loaded Checkpoint: {args.checkpoint}")
    print(f"Model            : {model_name} (input_size={input_size})")
    print(f"Hold-out Method  : {hold_out_method}")
    print(f"Device           : {device}")
    print(f"FF++ Directory   : {args.ffpp_dir}")
    print(f"Splits Directory : {args.splits_dir}")

    # 2. Build test split
    if os.path.isdir(args.splits_dir) and (Path(args.splits_dir) / "test.json").is_file():
        print(f"Using OFFICIAL test split from {args.splits_dir}...")
        _, _, test_dataset_raw = make_official_split(
            args.ffpp_dir,
            splits_dir=args.splits_dir,
            image_size=input_size,
            hold_out_method=hold_out_method,
        )
        test_samples = test_dataset_raw.samples
    else:
        print("WARNING: Official split JSONs not found. Falling back to make_split()...")
        _, _, test_dataset_raw = make_split(
            args.ffpp_dir,
            image_size=input_size,
            hold_out_method=hold_out_method,
        )
        test_samples = test_dataset_raw.samples

    print(f"Test split contains {len(test_samples)} image crops.")

    # Base eval transform (DeepScan normalizes to [-1, 1])
    base_eval_transform = get_transforms(split="test", image_size=input_size)

    output_json_path = (
        args.output_json
        if args.output_json
        else str(Path("results") / f"robustness_{model_name}.json")
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
    os.makedirs(args.save_scores_dir, exist_ok=True)

    robustness_results = {
        "model": model_name,
        "checkpoint": args.checkpoint,
        "hold_out_method": hold_out_method,
        "conditions": {},
    }

    print("\n" + "=" * 80)
    print(f"{'Condition':<25} | {'Slice':<16} | {'AUC':<8} | {'EER':<8} | {'Accuracy':<8} | {'Total (R/F)'}")
    print("-" * 80)

    for condition in PERTURBATION_CONDITIONS:
        perturb_fn = get_perturbation_fn(condition)
        dataset_transform = PerturbedTransform(base_eval_transform, perturb_fn)

        test_dataset = DeepFakeDataset(test_samples, transform=dataset_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=False,
        )

        vids, y_true, y_score = compute_video_scores(model, test_loader, device)
        cond_eval = evaluate_slices(vids, y_true, y_score)
        robustness_results["conditions"][condition] = cond_eval

        # Save scores CSV for this condition
        cond_csv = Path(args.save_scores_dir) / f"{model_name}_{condition}.csv"
        save_condition_scores_csv(str(cond_csv), vids, y_true, y_score, split_name="test")

        # Print overall
        ov = cond_eval["overall"]
        auc_s = f"{ov['auc']:.4f}" if "auc" in ov else "N/A"
        eer_s = f"{ov['eer']:.4f}" if "eer" in ov else "N/A"
        acc_s = f"{ov['accuracy']:.4f}" if "accuracy" in ov else "N/A"
        cnt_s = f"{ov['total_videos']} ({ov['real_videos']}R/{ov['fake_videos']}F)"
        print(f"{condition:<25} | {'overall':<16} | {auc_s:<8} | {eer_s:<8} | {acc_s:<8} | {cnt_s}")

        # Print per method
        for m, mv in cond_eval.get("per_method", {}).items():
            m_auc = f"{mv['auc']:.4f}" if "auc" in mv else "N/A"
            m_eer = f"{mv['eer']:.4f}" if "eer" in mv else "N/A"
            m_acc = f"{mv['accuracy']:.4f}" if "accuracy" in mv else "N/A"
            m_cnt = f"{mv['total_videos']} ({mv['real_videos']}R/{mv['fake_videos']}F)"
            print(f"{'':<25} | {m:<16} | {m_auc:<8} | {m_eer:<8} | {m_acc:<8} | {m_cnt}")

    # Save summary JSON
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(robustness_results, f, indent=2)

    print("\n" + "=" * 80)
    print(f"Robustness evaluation complete!")
    print(f"Summary JSON saved to : {output_json_path}")
    print(f"Scores CSVs saved to  : {args.save_scores_dir}/")
    print("=" * 80)


if __name__ == "__main__":
    main()
