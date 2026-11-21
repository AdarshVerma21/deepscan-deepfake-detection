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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DeepScan checkpoint across in-dataset and cross-dataset benchmarks."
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
) -> Dict[str, any]:
    """Runs video-level evaluation on a DeepFakeDataset."""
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

    return {
        "dataset_name": dataset_name,
        "auc": metrics["auc"],
        "eer": metrics["eer"],
        "accuracy": metrics["accuracy"],
        "total_videos": summary["total_videos"],
        "real_videos": summary["real_videos"],
        "fake_videos": summary["fake_videos"],
        "total_frames": summary["total_frames"],
    }


def main():
    args = parse_args()
    ckpt_path = Path(args.checkpoint)

    if not ckpt_path.exists():
        print(f"[Error] Checkpoint '{ckpt_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    print(f"Checkpoint Path    : {ckpt_path.resolve()}")
    print(f"Evaluation Device  : {device}")
    print(f"FF++ Test Root     : {args.ffpp_dir}")
    print(f"Split Mode         : {split_mode_label}")
    print(f"Splits Directory   : {splits_dir}")
    print(f"Cross-Eval Targets : {args.cross_dirs if args.cross_dirs else 'None specified'}")
    if is_smoke_test:
        print(f"Max Samples (Smoke): {args.max_samples}")

    # 1. Load Checkpoint & Model
    print("\nLoading checkpoint...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        model_name = checkpoint.get("model_name", "legacy_xception")
        best_auc = checkpoint.get("best_val_auc", None)
        print(f"Loaded '{model_name}' checkpoint (Trained Best Val AUC: {best_auc})")
    else:
        state_dict = checkpoint
        model_name = "legacy_xception"

    model = timm.create_model(model_name, pretrained=False, num_classes=1)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    all_eval_results: Dict[str, dict] = {}

    # 2. In-Dataset Evaluation: FF++ Test Split (Official if available, else error in real mode or random fallback in smoke test)
    ffpp_path = Path(args.ffpp_dir)

    if ffpp_path.exists() and any((ffpp_path / c).exists() for c in ["real", "fake"]):
        print(f"\n[1] Evaluating In-Dataset: FF++ Test Split from {ffpp_path}...")
        if has_official_splits:
            print(f"  [Split Mode] Using OFFICIAL split from '{splits_dir}'...")
            _, _, ffpp_test_ds = make_official_split(
                data_dir=ffpp_path,
                splits_dir=splits_dir,
                image_size=299,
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
            _, _, ffpp_test_ds = make_split(
                data_dir=ffpp_path,
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                seed=args.seed,
                image_size=299,
            )

        if args.max_samples is not None:
            ffpp_test_ds.samples = ffpp_test_ds.samples[:args.max_samples]

        if len(ffpp_test_ds) > 0:
            res = evaluate_dataset(
                dataset_name="FF++ (In-Dataset Test)",
                dataset=ffpp_test_ds,
                model=model,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            all_eval_results["FF++ (In-Dataset)"] = res
        else:
            print("  [Warning] FF++ test split has 0 frames.")
    else:
        print(f"\n[Notice] FF++ directory '{ffpp_path}' not found. Skipping in-dataset test.")

    # 3. Cross-Dataset Evaluation on each passed folder
    for idx, folder_str in enumerate(args.cross_dirs, start=2):
        folder = Path(folder_str)
        ds_name = folder.stem.replace("_faces", "").upper()
        print(f"\n[{idx}] Evaluating Cross-Dataset: {ds_name} ({folder})...")

        ds = load_dataset_from_folder(
            folder_path=folder,
            image_size=299,
            max_samples=args.max_samples,
        )

        if ds is not None and len(ds) > 0:
            res = evaluate_dataset(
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
    print(f"{'Benchmark Dataset':<25} | {'AUC':<8} | {'EER':<8} | {'Accuracy':<8} | {'Videos':<8} | {'Frames':<8}")
    print("-" * 70)
    for name, r in all_eval_results.items():
        print(
            f"{r['dataset_name']:<25} | "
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
        "device": str(device),
        "results": all_eval_results,
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print(f"\nResults saved successfully to: {out_json_path.resolve()}")


if __name__ == "__main__":
    main()
