"""
src/eval/metrics.py

Evaluation metrics and video-level score aggregation for Deepfake Detection.
- evaluate_loader: Runs model over a DataLoader, averages frame-level fake probabilities
  per video_id, and returns video-level scores and labels.
- report: Computes video-level AUC, EER (Equal Error Rate), and accuracy.
"""

from typing import Dict, Tuple, Union, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Computes Equal Error Rate (EER) where False Positive Rate == False Negative Rate.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr

    # Find threshold index where FPR and FNR are closest
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer


def evaluate_loader(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """
    Runs model over a DataLoader, averages frame-level fake probabilities per video_id,
    and returns video-level scores and labels.

    Args:
        model: Trained or evaluating PyTorch model (outputs binary logit).
        dataloader: DataLoader yielding (image_tensor, label, video_id).
        device: torch.device (cpu or cuda).

    Returns:
        Tuple of (video_scores, video_labels):
          - video_scores: Dict mapping video_id -> mean fake probability in [0, 1].
          - video_labels: Dict mapping video_id -> ground truth binary label (0 or 1).
    """
    model.eval()
    video_probs: Dict[str, list] = {}
    video_labels: Dict[str, int] = {}

    with torch.no_grad():
        for batch in dataloader:
            images, labels, video_ids = batch
            images = images.to(device)

            logits = model(images)
            if logits.ndim > 1:
                logits = logits.squeeze(-1)

            probs = torch.sigmoid(logits).detach().cpu().numpy()
            labels_np = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.array(labels)

            # Convert to 1D array if single item
            probs = np.atleast_1d(probs)
            labels_np = np.atleast_1d(labels_np)

            for prob, lbl, vid in zip(probs, labels_np, video_ids):
                video_probs.setdefault(vid, []).append(float(prob))
                video_labels[vid] = int(lbl)

    # Average frame-level fake probabilities per video
    video_scores: Dict[str, float] = {
        vid: float(np.mean(plist)) for vid, plist in video_probs.items()
    }

    return video_scores, video_labels


def report(
    video_scores: Union[Dict[str, float], np.ndarray, list],
    video_labels: Union[Dict[str, int], np.ndarray, list],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Computes AUC, EER, and Accuracy from video-level scores and ground truth labels.

    Args:
        video_scores: Dict of {video_id: score} or aligned 1D array-like of predicted scores.
        video_labels: Dict of {video_id: label} or aligned 1D array-like of binary labels.
        threshold: Decision threshold for classification accuracy (default: 0.5).

    Returns:
        Dict containing:
          - "auc": float (Area Under ROC Curve)
          - "eer": float (Equal Error Rate)
          - "accuracy": float (Binary classification accuracy)
    """
    if isinstance(video_scores, dict) and isinstance(video_labels, dict):
        common_keys = sorted(list(set(video_scores.keys()).intersection(set(video_labels.keys()))))
        if not common_keys:
            return {"auc": 0.0, "eer": 0.0, "accuracy": 0.0}
        y_score = np.array([video_scores[k] for k in common_keys], dtype=np.float64)
        y_true = np.array([video_labels[k] for k in common_keys], dtype=np.int64)
    else:
        y_score = np.asarray(video_scores, dtype=np.float64)
        y_true = np.asarray(video_labels, dtype=np.int64)

    if len(y_true) == 0:
        return {"auc": 0.0, "eer": 0.0, "accuracy": 0.0}

    # Accuracy calculation
    y_pred = (y_score >= threshold).astype(int)
    acc = float(accuracy_score(y_true, y_pred))

    # Check for presence of both classes for ROC metrics
    unique_classes = np.unique(y_true)
    if len(unique_classes) > 1:
        auc = float(roc_auc_score(y_true, y_score))
        eer = float(compute_eer(y_true, y_score))
    else:
        # If single class is present (e.g. smoke test subset), ROC is undefined
        auc = 1.0 if acc == 1.0 else 0.5
        eer = 0.0 if acc == 1.0 else 0.5

    return {
        "auc": round(auc, 4),
        "eer": round(eer, 4),
        "accuracy": round(acc, 4),
    }
