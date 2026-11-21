#!/usr/bin/env python3
"""
train.py

Training pipeline for DeepScan Deepfake Detection:
- Architecture: timm legacy_xception (pretrained=True, num_classes=1)
- Loss: BCEWithLogitsLoss
- Optimizer: AdamW (lr=1e-4, weight_decay=1e-4)
- Scheduler: CosineAnnealingLR
- Mixed Precision (AMP): Enabled automatically when CUDA is available
- Evaluation: Video-level AUC, EER, and Accuracy evaluated on validation split each epoch
- Checkpoint: Saves best model (best_model.pth) and saves state every epoch (last.pth)
- Resuming: Supports --resume to continue seamlessly from the last checkpoint
- Save Directory: Supports --save-dir for custom locations (e.g., Google Drive paths)
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import timm
from tqdm import tqdm

from src.data.dataset import make_split, make_official_split, create_dataloaders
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
        description="Fine-tune deepfake detection models via timm."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="legacy_xception",
        choices=VALID_MODELS,
        help="Model architecture via timm (choices: legacy_xception, efficientnet_b4, convnext_tiny; default: legacy_xception).",
    )
    parser.add_argument(
        "--hold-out-method",
        "--hold_out_method",
        type=str,
        default="none",
        choices=VALID_HOLD_OUT,
        help="Manipulation method to hold out from train and val (choices: Deepfakes, Face2Face, FaceSwap, NeuralTextures, none; default: none).",
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        type=str,
        default="data/ffpp_faces",
        help="Path to directory containing 'real' and 'fake' face crops (default: data/ffpp_faces).",
    )
    parser.add_argument(
        "--save-dir",
        "--save_dir",
        type=str,
        default=None,
        help="Directory to save checkpoints (e.g., results/ or a Google Drive path).",
    )
    parser.add_argument(
        "--output-path",
        "--output_path",
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to save the best model checkpoint (default: <save-dir>/best_model.pth).",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        default=False,
        help="Resume training from last checkpoint (default: <save-dir>/last.pth, or specify path).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Number of training epochs (default: 8).",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for training and evaluation (default: 32).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for AdamW (default: 1e-4).",
    )
    parser.add_argument(
        "--weight-decay",
        "--weight_decay",
        type=float,
        default=1e-4,
        help="Weight decay for AdamW (default: 1e-4).",
    )
    parser.add_argument(
        "--max-samples",
        "--max_samples",
        type=int,
        default=None,
        help="Limit number of samples per split for quick smoke tests (default: None).",
    )
    parser.add_argument(
        "--num-workers",
        "--num_workers",
        type=int,
        default=0 if os.name == "nt" else 2,
        help="Number of DataLoader workers (default: 0 on Windows, 2 on Linux).",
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
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    scaler: Optional[torch.cuda.amp.GradScaler],
    epoch: int,
    total_epochs: int,
) -> float:
    """Trains the model for one epoch and returns the average batch loss."""
    model.train()
    running_loss = 0.0
    total_batches = len(dataloader)

    desc = f"Epoch [{epoch + 1}/{total_epochs}] Training"
    pbar = tqdm(dataloader, desc=desc, leave=False)

    for images, labels, _ in pbar:
        images = images.to(device)
        targets = labels.to(device).float()

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(images)
                if logits.ndim > 1:
                    logits = logits.squeeze(-1)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            if logits.ndim > 1:
                logits = logits.squeeze(-1)
            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix({"batch_loss": f"{loss.item():.4f}"})

    epoch_loss = running_loss / max(1, total_batches)
    return epoch_loss


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    image_size = MODEL_INPUT_SIZES[args.model]

    # Resolve save directory and checkpoint file paths (<save-dir>/<model>/)
    base_save_dir = Path(args.save_dir) if args.save_dir else Path("results")
    model_save_dir = base_save_dir / args.model
    model_save_dir.mkdir(parents=True, exist_ok=True)

    best_checkpoint_path = Path(args.output_path) if args.output_path else (model_save_dir / "best_model.pth")
    best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    last_checkpoint_path = model_save_dir / "last.pth"

    # Device & Mixed Precision configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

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

    print("=" * 65)
    print(f" DeepScan: Model Training ({args.model})")
    print("=" * 65)
    print(f"Model Architecture   : {args.model} (Input Size: {image_size}x{image_size})")
    print(f"Split Mode           : {split_mode_label}")
    print(f"Hold-Out Method      : {args.hold_out_method}")
    print(f"Device               : {device} (Mixed Precision AMP: {use_amp})")
    print(f"Dataset Root         : {args.data_dir}")
    print(f"Save Directory       : {model_save_dir}")
    print(f"Best Checkpoint Path : {best_checkpoint_path}")
    print(f"Last Checkpoint Path : {last_checkpoint_path}")
    print(f"Splits Directory     : {splits_dir}")
    print(f"Target Epochs        : {args.epochs}")
    print(f"Batch Size           : {args.batch_size}")
    print(f"Learning Rate        : {args.lr}")
    print(f"Weight Decay         : {args.weight_decay}")
    if args.max_samples:
        print(f"Max Samples (Smoke)  : {args.max_samples}")

    # 1. Prepare Datasets (Official FF++ split if JSONs exist, else error in real training or random fallback in smoke test)
    if has_official_splits:
        print(f"\n[Split Mode] Using OFFICIAL split from '{splits_dir}'...")
        train_ds, val_ds, test_ds = make_official_split(
            data_dir=args.data_dir,
            splits_dir=splits_dir,
            image_size=image_size,
            hold_out_method=args.hold_out_method,
        )
    else:
        if not is_smoke_test:
            print(
                f"\n[Error] Real-training mode requires official FF++ split JSONs, "
                f"but valid train.json, val.json, and test.json were not found in '{splits_dir}'.",
                file=sys.stderr,
            )
            print("Please ensure official split files exist at data/splits/ before running real training.", file=sys.stderr)
            sys.exit(1)

        print(f"\n[Split Mode] Using RANDOM fallback (smoke test mode with max_samples={args.max_samples})...")
        train_ds, val_ds, test_ds = make_split(
            data_dir=args.data_dir,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=args.seed,
            image_size=image_size,
            hold_out_method=args.hold_out_method,
        )

    # Handle --max-samples for smoke testing
    if args.max_samples is not None:
        train_ds.samples = train_ds.samples[: args.max_samples]
        val_ds.samples = val_ds.samples[: args.max_samples]
        test_ds.samples = test_ds.samples[: args.max_samples]

    print("\nDataset Summary:")
    print("  Train:", train_ds.summary())
    print("  Val:  ", val_ds.summary())
    print("  Test: ", test_ds.summary())

    if len(train_ds) == 0:
        print("\n[Error] Training dataset is empty. Check data directory.", file=sys.stderr)
        sys.exit(1)

    # 2. Build DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Initialize Model: timm model (num_classes=1)
    print(f"\nLoading pretrained {args.model}...")
    model = timm.create_model(args.model, pretrained=True, num_classes=1)
    model = model.to(device)

    # 4. Criterion, Optimizer, and Cosine Scheduler
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6,
    )

    start_epoch = 0
    best_val_auc = -1.0

    # 5. Handle Resuming from Checkpoint
    if args.resume:
        if isinstance(args.resume, str):
            resume_path = Path(args.resume)
        else:
            resume_path = last_checkpoint_path

        if not resume_path.exists():
            print(f"[Warning] Resume checkpoint '{resume_path}' not found. Starting from scratch.", file=sys.stderr)
        else:
            print(f"\n[Info] Resuming training from checkpoint: {resume_path}")
            checkpoint = torch.load(resume_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                # Adjust T_max if epochs increased
                scheduler.T_max = args.epochs

            if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])

            start_epoch = checkpoint.get("epoch", 0)
            best_val_auc = checkpoint.get("best_val_auc", -1.0)
            print(f"[Info] Resumed state: Completed epochs = {start_epoch}, Previous Best Val AUC = {best_val_auc:.4f}")

    if start_epoch >= args.epochs:
        print(f"\n[Info] Current completed epochs ({start_epoch}) >= target epochs ({args.epochs}). Nothing to train.")
        return

    # 6. Training Loop & Validation Evaluation
    print(f"\nStarting training loop from epoch {start_epoch + 1} to {args.epochs}...")
    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            use_amp=use_amp,
            scaler=scaler,
            epoch=epoch,
            total_epochs=args.epochs,
        )

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Evaluate video-level metrics on validation set
        val_scores, val_labels = evaluate_loader(
            model=model,
            dataloader=val_loader,
            device=device,
        )
        val_metrics = report(val_scores, val_labels)
        val_auc = val_metrics["auc"]
        val_eer = val_metrics["eer"]
        val_acc = val_metrics["accuracy"]

        print(
            f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val AUC: {val_auc:.4f} | "
            f"Val EER: {val_eer:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # Checkpoint payload
        checkpoint_data = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_auc": best_val_auc,
            "val_metrics": val_metrics,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "model_name": args.model,
            "input_size": image_size,
            "hold_out_method": args.hold_out_method,
        }

        # Save 'last.pth' every epoch
        torch.save(checkpoint_data, str(last_checkpoint_path))
        print(f"  --> Saved last checkpoint to {last_checkpoint_path}")

        # Save 'best_model.pth' if best video-level AUC achieved
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            checkpoint_data["best_val_auc"] = best_val_auc
            torch.save(checkpoint_data, str(best_checkpoint_path))
            print(f"  --> Saved new best checkpoint to {best_checkpoint_path} (AUC: {best_val_auc:.4f})")

    print("\n" + "=" * 65)
    print(f"Training completed! Best Validation AUC: {best_val_auc:.4f}")
    print(f"Best checkpoint stored at: {best_checkpoint_path}")
    print(f"Last checkpoint stored at: {last_checkpoint_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
