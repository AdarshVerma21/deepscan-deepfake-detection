#!/usr/bin/env python3
"""
scripts/eval_cross.py

Cross-dataset and In-dataset evaluation for DeepScan:
- Loads a trained checkpoint (e.g. best_model.pth) with no retraining.
- Evaluates on the in-dataset FF++ test split from make_split().
- Evaluates on one or more external cross-dataset face crop folders (e.g. Celeb-DF, DFDC).
- Aggregates frame probabilities to video-level and computes AUC, EER, and Accuracy.
- Prints a structured comparison table and saves results to results/cross_<model>.json.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader
import timm

# Ensure repo root is on sys.path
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DeepScan checkpoint across in-dataset and cross-dataset benchmarks."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=VALID_MODELS,
        help="Model architecture via timm (choices: legacy_xception, efficientnet_b4, convnext_tiny; default: infer from checkpoint or legacy_xception).",
    )
    parser.add_argument(
        "--hold-out-method",
        "--hold_out_method",
        type=str,
        default=None,
        choices=VALID_HOLD_OUT,
        help="Manipulation method held out during training (choices: Deepfakes, Face2Face, FaceSwap, NeuralTextures, none; default: infer from checkpoint or none).",
    )
    parser.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        default="results/best_model.pth",
        help="Path to trained model checkpoint (default: results/best_model.pth).",
    )
    parser.add_argument(
        "--ffpp-dir",
        "--ffpp_dir",
        type=str,
        default="data/ffpp_faces",
        help="Path to FaceForensics++ face crops directory (default: data/ffpp_faces).",
    )
    parser.add_argument(
        "--cross-dirs",
        "--cross_dirs",
        nargs="*",
        default=[],
        help="Paths to external dataset directories to evaluate (e.g. data/celebdf_faces data/dfdc_faces).",
    )
    parser.add_argument(
        "--output-json",
        "--output_json",
        type=str,
        default=None,
        help="Path to save evaluation JSON (default: results/cross_<model_stem>.json).",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for evaluation DataLoader (default: 32).",
    )
    parser.add_argument(
        "--num-workers",
        "--num_workers",
        type=int,
        default=0 if os.name == "nt" else 2,
        help="DataLoader worker count (default: 0 on Windows, 2 on Linux).",
    )
    parser.add_argument(
        "--splits-dir",
        "--splits_dir",
        type=str,
        default="data/splits",
        help="Path to directory containing official split JSON files (default: data/splits).",
    )
    parser.add_argument(
        "--save-scores",
        "--save_scores",
        type=str,
        default=None,
        help="Path to save per-video scores CSV for FF++ val and test splits (columns: split, video_id, method, label, score).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for FF++ test split reproduction (default: 42).",
    )
    parser.add_argument(
        "--max-samples",
        "--max_samples",
        type=int,
        default=None,
        help="Optional max samples per dataset for fast smoke testing.",
    )
    return parser.parse_args()


def load_dataset_from_folder(
    folder_path: Path,
    image_size: int = 299,
    max_samples: Optional[int] = None,
) -> Optional[DeepFakeDataset]:
    """
    Scans a folder containing 'real' and 'fake' subfolders,
    treating the whole folder as an evaluation dataset.
    """
    if not folder_path.exists():
        return None

    valid_exts = {".jpg", ".jpeg", ".png"}
    samples: List[Tuple[str, int, str]] = []

    for label_name in ["real", "fake"]:
        class_dir = folder_path / label_name
        if not class_dir.exists():
            continue

        label_int = LABEL_MAP[label_name]
        for entry in os.scandir(class_dir):
            if entry.is_file() and Path(entry.name).suffix.lower() in valid_exts:
                vid = parse_video_id(entry.name)
                samples.append((entry.path, label_int, vid))

    if not samples:
        return None

    if max_samples is not None:
        samples = samples[:max_samples]

    eval_transform = get_transforms(split="test", image_size=image_size)
    return DeepFakeDataset(samples=samples, transform=eval_transform)


def evaluate_dataset(
    dataset_name: str,
    dataset: DeepFakeDataset,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Tuple[Dict[str, any], Dict[str, float], Dict[str, int]]:
    """Runs video-level evaluation on a DeepFakeDataset and returns metrics dict, scores, and labels."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    scores, labels = evaluate_loader(model=model, dataloader=loader, device=device)
    metrics = report(scores, labels)
    summary = dataset.summary()

    res = {
        "dataset_name": dataset_name,
        "auc": metrics["auc"],
        "eer": metrics["eer"],
        "accuracy": metrics["accuracy"],
        "total_videos": summary["total_videos"],
        "real_videos": summary["real_videos"],
        "fake_videos": summary["fake_videos"],
        "total_frames": summary["total_frames"],
    }
    return res, scores, labels


def main():
    args = parse_args()
    ckpt_path = Path(args.checkpoint)

    if not ckpt_path.exists():
        print(f"[Error] Checkpoint '{ckpt_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Checkpoint & Inspect Metadata
    print("\nLoading checkpoint...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        ckpt_model_name = checkpoint.get("model_name", "legacy_xception")
        ckpt_hold_out = checkpoint.get("hold_out_method", "none")
        best_auc = checkpoint.get("best_val_auc", None)
        print(f"Loaded '{ckpt_model_name}' checkpoint (Trained Best Val AUC: {best_auc})")
    else:
        state_dict = checkpoint
        ckpt_model_name = "legacy_xception"
        ckpt_hold_out = "none"

    model_name = args.model if args.model is not None else ckpt_model_name
    hold_out_method = args.hold_out_method if args.hold_out_method is not None else ckpt_hold_out
    image_size = MODEL_INPUT_SIZES.get(model_name, 299)

    # Check official splits
    splits_dir = Path(args.splits_dir)
    has_official_splits = (
        splits_dir.exists()
        and (splits_dir / "train.json").exists()
        and (splits_dir / "val.json").exists()
        and (splits_dir / "test.json").exists()
    )
    is_smoke_test = (args.max_samples is not None)
    split_mode_label = "OFFICIAL split" if has_official_splits else "RANDOM fallback"

    print("=" * 70)
    print(" DeepScan: Cross-Dataset & In-Dataset Evaluation")
    print("=" * 70)
    print(f"Model Architecture : {model_name} (Input Size: {image_size}x{image_size})")
    print(f"Split Mode         : {split_mode_label}")
    print(f"Hold-Out Method    : {hold_out_method}")
    print(f"Checkpoint Path    : {ckpt_path.resolve()}")
    print(f"Evaluation Device  : {device}")
    print(f"FF++ Test Root     : {args.ffpp_dir}")
    print(f"Splits Directory   : {splits_dir}")
    print(f"Cross-Eval Targets : {args.cross_dirs if args.cross_dirs else 'None specified'}")
    if is_smoke_test:
        print(f"Max Samples (Smoke): {args.max_samples}")

    model = timm.create_model(model_name, pretrained=False, num_classes=1)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    all_eval_results: Dict[str, dict] = {}

    # 2. In-Dataset Evaluation: FF++ Test Split (Official if available, else error in real mode or random fallback in smoke test)
    ffpp_path = Path(args.ffpp_dir)
    ffpp_val_ds = None
    ffpp_test_ds = None
    ffpp_test_scores: Dict[str, float] = {}
    ffpp_test_labels: Dict[str, int] = {}

    if ffpp_path.exists() and any((ffpp_path / c).exists() for c in ["real", "fake"]):
        print(f"\n[1] Evaluating In-Dataset: FF++ Test Split from {ffpp_path}...")
        if has_official_splits:
            print(f"  [Split Mode] Using OFFICIAL split from '{splits_dir}'...")
            _, ffpp_val_ds, ffpp_test_ds = make_official_split(
                data_dir=ffpp_path,
                splits_dir=splits_dir,
                image_size=image_size,
                hold_out_method=hold_out_method,
            )
        else:
            if not is_smoke_test:
                print(
                    f"\n[Error] Real evaluation mode requires official FF++ split JSONs, "
                    f"but valid train.json, val.json, and test.json were not found in '{splits_dir}'.",
                    file=sys.stderr,
                )
                print("Please ensure official split files exist at data/splits/ before running real evaluation.", file=sys.stderr)
                sys.exit(1)

            print(f"  [Split Mode] Using RANDOM fallback (smoke test mode with max_samples={args.max_samples})...")
            _, ffpp_val_ds, ffpp_test_ds = make_split(
                data_dir=ffpp_path,
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                seed=args.seed,
                image_size=image_size,
                hold_out_method=hold_out_method,
            )

        if args.max_samples is not None:
            ffpp_test_ds.samples = ffpp_test_ds.samples[:args.max_samples]
            if ffpp_val_ds is not None:
                ffpp_val_ds.samples = ffpp_val_ds.samples[:args.max_samples]

        if len(ffpp_test_ds) > 0:
            real_samples = [s for s in ffpp_test_ds.samples if s[1] == 0]
            fake_samples = [s for s in ffpp_test_ds.samples if s[1] == 1]

            # 1. Evaluate Overall FF++ In-Dataset Test (Real vs All Fakes)
            print(f"\n  Evaluating FF++ (Overall Test) [{len(real_samples)} real, {len(fake_samples)} fake frames]...")
            res, ffpp_test_scores, ffpp_test_labels = evaluate_dataset(
                dataset_name="FF++ (Overall Test)",
                dataset=ffpp_test_ds,
                model=model,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            all_eval_results["FF++ (Overall Test)"] = res

            # 2. Evaluate each manipulation method separately (Real test videos vs that method's fake test videos)
            ffpp_methods = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
            # Detect any additional methods present in test fake samples
            extra_methods = set()
            for s in fake_samples:
                vid_m = s[2].split("_")[0]
                if not any(vid_m.lower() == sm.lower() for sm in ffpp_methods):
                    extra_methods.add(vid_m)
            all_target_methods = ffpp_methods + sorted(list(extra_methods))

            for m in all_target_methods:
                m_fakes = [s for s in fake_samples if s[2].split("_")[0].lower() == m.lower()]
                m_label = f"FF++ ({m})"
                if m_fakes and real_samples:
                    print(f"  Evaluating {m_label} [{len(real_samples)} real, {len(m_fakes)} fake frames]...")
                    m_ds = DeepFakeDataset(
                        samples=real_samples + m_fakes,
                        transform=get_transforms(split="test", image_size=image_size),
                    )
                    res, _, _ = evaluate_dataset(
                        dataset_name=m_label,
                        dataset=m_ds,
                        model=model,
                        device=device,
                        batch_size=args.batch_size,
                        num_workers=args.num_workers,
                    )
                    all_eval_results[m_label] = res
                elif not m_fakes:
                    print(f"  [Notice] No test frames found for method '{m}'. Skipping {m_label}.")

            # 3. If hold-out method is specified, report separate metrics for held-out fakes vs seen fakes
            hold_out_lower = (
                hold_out_method.strip().lower()
                if hold_out_method and hold_out_method.strip().lower() != "none"
                else None
            )

            if hold_out_lower is not None:
                held_out_samples = [s for s in real_samples] + [
                    s for s in fake_samples if s[2].split("_")[0].lower() == hold_out_lower
                ]
                seen_samples = [s for s in real_samples] + [
                    s for s in fake_samples if s[2].split("_")[0].lower() != hold_out_lower
                ]

                # Evaluate Held-Out
                held_name = f"FF++ (Held-out: {hold_out_method})"
                if len(held_out_samples) > len(real_samples):
                    print(f"  Evaluating {held_name}...")
                    held_out_ds = DeepFakeDataset(
                        samples=held_out_samples,
                        transform=get_transforms(split="test", image_size=image_size),
                    )
                    res, _, _ = evaluate_dataset(
                        dataset_name=held_name,
                        dataset=held_out_ds,
                        model=model,
                        device=device,
                        batch_size=args.batch_size,
                        num_workers=args.num_workers,
                    )
                    all_eval_results[held_name] = res

                # Evaluate Seen Methods
                seen_name = "FF++ (Seen Methods)"
                if len(seen_samples) > len(real_samples):
                    print(f"  Evaluating {seen_name}...")
                    seen_ds = DeepFakeDataset(
                        samples=seen_samples,
                        transform=get_transforms(split="test", image_size=image_size),
                    )
                    res, _, _ = evaluate_dataset(
                        dataset_name=seen_name,
                        dataset=seen_ds,
                        model=model,
                        device=device,
                        batch_size=args.batch_size,
                        num_workers=args.num_workers,
                    )
                    all_eval_results[seen_name] = res
        else:
            print("  [Warning] FF++ test split has 0 frames.")

        # Save per-video scores for val and test splits if requested
        if args.save_scores:
            print(f"\n  [Scores] Evaluating FF++ Val split to save predictions...")
            val_scores: Dict[str, float] = {}
            val_labels: Dict[str, int] = {}
            if ffpp_val_ds is not None and len(ffpp_val_ds) > 0:
                val_loader = DataLoader(
                    ffpp_val_ds,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=(device.type == "cuda"),
                )
                val_scores, val_labels = evaluate_loader(model=model, dataloader=val_loader, device=device)

            save_csv_path = Path(args.save_scores)
            save_csv_path.parent.mkdir(parents=True, exist_ok=True)
            import csv

            def extract_method(video_id: str, label: int) -> str:
                if label == 0 or video_id.startswith("real_") or video_id == "real":
                    return "real"
                for known in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
                    if video_id.lower().startswith(known.lower()):
                        return known
                if "_" in video_id:
                    return video_id.split("_")[0]
                return "fake"

            with open(save_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["split", "video_id", "method", "label", "score"])
                for vid in sorted(val_scores.keys()):
                    lbl = val_labels[vid]
                    m = extract_method(vid, lbl)
                    writer.writerow(["val", vid, m, lbl, f"{val_scores[vid]:.6f}"])
                for vid in sorted(ffpp_test_scores.keys()):
                    lbl = ffpp_test_labels[vid]
                    m = extract_method(vid, lbl)
                    writer.writerow(["test", vid, m, lbl, f"{ffpp_test_scores[vid]:.6f}"])

            print(f"  [Scores Saved] Successfully wrote per-video scores to: {save_csv_path.resolve()} ({len(val_scores)} val, {len(ffpp_test_scores)} test)")
    else:
        print(f"\n[Notice] FF++ directory '{ffpp_path}' not found. Skipping in-dataset test.")
        if args.save_scores:
            print(f"  [Warning] Cannot save FF++ scores: '{ffpp_path}' does not exist.")

    # 3. Cross-Dataset Evaluation on each passed folder
    for idx, folder_str in enumerate(args.cross_dirs, start=2):
        folder = Path(folder_str)
        ds_name = folder.stem.replace("_faces", "").upper()
        print(f"\n[{idx}] Evaluating Cross-Dataset: {ds_name} ({folder})...")

        ds = load_dataset_from_folder(
            folder_path=folder,
            image_size=image_size,
            max_samples=args.max_samples,
        )

        if ds is not None and len(ds) > 0:
            res, _, _ = evaluate_dataset(
                dataset_name=f"{ds_name} (Cross-Dataset)",
                dataset=ds,
                model=model,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            all_eval_results[ds_name] = res
        else:
            print(f"  [Warning] No valid face crops found in '{folder}'. Skipping.")

    # 4. Display Results Table
    print("\n" + "=" * 70)
    print(f"{'Benchmark Dataset':<28} | {'AUC':<8} | {'EER':<8} | {'Accuracy':<8} | {'Videos':<8} | {'Frames':<8}")
    print("-" * 70)
    for name, r in all_eval_results.items():
        print(
            f"{r['dataset_name']:<28} | "
            f"{r['auc']:<8.4f} | "
            f"{r['eer']:<8.4f} | "
            f"{r['accuracy']:<8.4f} | "
            f"{r['total_videos']:<8} | "
            f"{r['total_frames']:<8}"
        )
    print("=" * 70)

    # 5. Save JSON Report
    if args.output_json:
        out_json_path = Path(args.output_json)
    else:
        stem = ckpt_path.stem
        out_json_path = Path(f"results/cross_{stem}.json")

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_data = {
        "checkpoint": str(ckpt_path.resolve()),
        "model_name": model_name,
        "input_size": image_size,
        "hold_out_method": hold_out_method,
        "device": str(device),
        "results": all_eval_results,
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print(f"\nResults saved successfully to: {out_json_path.resolve()}")


if __name__ == "__main__":
    main()
