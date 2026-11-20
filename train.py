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
- Checkpoint: Saves best model based on video-level validation AUC
- CLI: Configurable data root, checkpoint output path, and --max-samples for smoke testing.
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

from src.data.dataset import make_split, create_dataloaders
from src.eval.metrics import evaluate_loader, report


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune timm legacy_xception for deepfake detection."
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        type=str,
        default="data/ffpp_faces",
        help="Path to directory containing 'real' and 'fake' face crops (default: data/ffpp_faces).",
    )
    parser.add_argument(
        "--output-path",
        "--output_path",
        "--checkpoint_path",
        type=str,
        default="results/best_model.pth",
        help="Output path to save the best model checkpoint (default: results/best_model.pth).",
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
        default=0 if os.name == "nt" else 4,
        help="Number of DataLoader workers (default: 0 on Windows, 4 on Linux).",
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
            with torch.cuda.amp.autocast():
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

    # Device & Mixed Precision configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    print("=" * 65)
    print(" DeepScan: Model Training (legacy_xception)")
    print("=" * 65)
    print(f"Device               : {device} (Mixed Precision AMP: {use_amp})")
    print(f"Dataset Root         : {args.data_dir}")
    print(f"Checkpoint Output    : {args.output_path}")
    print(f"Epochs               : {args.epochs}")
    print(f"Batch Size           : {args.batch_size}")
    print(f"Learning Rate        : {args.lr}")
    print(f"Weight Decay         : {args.weight_decay}")
    if args.max_samples:
        print(f"Max Samples (Smoke)  : {args.max_samples}")

    # 1. Prepare Datasets with make_split (video-partitioned 70/15/15)
    train_ds, val_ds, test_ds = make_split(
        data_dir=args.data_dir,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=args.seed,
        image_size=299,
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

    # 3. Initialize Model: timm legacy_xception (num_classes=1)
    print("\nLoading pretrained legacy_xception...")
    model = timm.create_model("legacy_xception", pretrained=True, num_classes=1)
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

    # 5. Training Loop & Validation Evaluation
    best_val_auc = -1.0
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("\nStarting training loop...")
    for epoch in range(args.epochs):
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

        # Save checkpoint if best video-level AUC achieved
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_auc": best_val_auc,
                "val_metrics": val_metrics,
                "model_name": "legacy_xception",
            }
            torch.save(checkpoint, str(output_path))
            print(f"  --> Saved new best checkpoint to {output_path} (AUC: {best_val_auc:.4f})")

    print("\n" + "=" * 65)
    print(f"Training completed! Best Validation AUC: {best_val_auc:.4f}")
    print(f"Best checkpoint stored at: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
