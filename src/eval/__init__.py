"""Evaluation metrics and video-level score aggregation for DeepScan."""

from src.eval.metrics import evaluate_loader, report, compute_eer

__all__ = ["evaluate_loader", "report", "compute_eer"]
