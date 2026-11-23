"""
src/eval/bootstrap.py

Statistical bootstrap evaluation for Deepfake Detection:
- Stratified video-level bootstrap (preserves real/fake balance).
- Computes 95% Confidence Intervals for AUC and EER.
- Paired bootstrap for comparing two models/fusions on the exact same resamples.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score


def safe_compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Computes Equal Error Rate (EER) with robustness against degenerate edge cases."""
    try:
        if len(np.unique(y_true)) < 2:
            return 0.5
        fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
        fnr = 1.0 - tpr
        diff = np.abs(fpr - fnr)
        if len(diff) == 0 or np.all(np.isnan(diff)):
            return 0.5
        idx = np.nanargmin(diff)
        eer = float((fpr[idx] + fnr[idx]) / 2.0)
        if np.isnan(eer):
            return 0.5
        return float(np.clip(eer, 0.0, 1.0))
    except Exception:
        return 0.5


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Safely calculates ROC AUC score, returning 0.5 on single-class degenerate inputs."""
    try:
        if len(np.unique(y_true)) < 2:
            return 0.5
        score = float(roc_auc_score(y_true, y_score))
        return 0.5 if np.isnan(score) else score
    except Exception:
        return 0.5


def bootstrap_ci(
    y_true: Union[np.ndarray, List[int]],
    y_score: Union[np.ndarray, List[float]],
    n_bootstraps: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Union[float, Tuple[float, float]]]:
    """
    Computes point estimates and bootstrap confidence intervals for AUC and EER.
    Resampling is stratified by binary label (real vs fake).

    Args:
        y_true: 1D array-like of binary ground truth labels (0=real, 1=fake).
        y_score: 1D array-like of predicted fake probabilities.
        n_bootstraps: Number of bootstrap resamples (default: 1000).
        ci_level: Confidence level (default: 0.95).
        seed: Random seed for deterministic reproducibility.

    Returns:
        dict:
            - auc: float point estimate
            - auc_ci: (lower, upper)
            - eer: float point estimate
            - eer_ci: (lower, upper)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    if len(y_true) != len(y_score):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} vs len(y_score)={len(y_score)}")

    real_indices = np.where(y_true == 0)[0]
    fake_indices = np.where(y_true == 1)[0]
    n_real = len(real_indices)
    n_fake = len(fake_indices)

    if n_real == 0 or n_fake == 0:
        return {
            "auc": 0.5,
            "auc_ci": (0.5, 0.5),
            "eer": 0.5,
            "eer_ci": (0.5, 0.5),
        }

    # Point estimates
    point_auc = safe_roc_auc(y_true, y_score)
    point_eer = safe_compute_eer(y_true, y_score)

    rng = np.random.RandomState(seed)
    boot_aucs = np.empty(n_bootstraps, dtype=float)
    boot_eers = np.empty(n_bootstraps, dtype=float)

    alpha = (1.0 - ci_level) / 2.0
    lower_pct = alpha * 100.0
    upper_pct = (1.0 - alpha) * 100.0

    for b in range(n_bootstraps):
        sampled_real = rng.choice(real_indices, size=n_real, replace=True)
        sampled_fake = rng.choice(fake_indices, size=n_fake, replace=True)
        boot_idx = np.concatenate([sampled_real, sampled_fake])

        y_t = y_true[boot_idx]
        y_s = y_score[boot_idx]

        boot_aucs[b] = safe_roc_auc(y_t, y_s)
        boot_eers[b] = safe_compute_eer(y_t, y_s)

    auc_ci = (float(np.percentile(boot_aucs, lower_pct)), float(np.percentile(boot_aucs, upper_pct)))
    eer_ci = (float(np.percentile(boot_eers, lower_pct)), float(np.percentile(boot_eers, upper_pct)))

    return {
        "auc": point_auc,
        "auc_ci": auc_ci,
        "eer": point_eer,
        "eer_ci": eer_ci,
    }


def paired_bootstrap_auc_diff(
    y_true: Union[np.ndarray, List[int]],
    y_score_a: Union[np.ndarray, List[float]],
    y_score_b: Union[np.ndarray, List[float]],
    n_bootstraps: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Union[float, Tuple[float, float], bool]]:
    """
    Performs a paired stratified bootstrap test for the AUC difference between Model A and Model B.
    Difference is defined as AUC(Model A) - AUC(Model B).

    Args:
        y_true: Ground truth binary labels.
        y_score_a: Predictions from Model A.
        y_score_b: Predictions from Model B.
        n_bootstraps: Number of bootstrap iterations (default: 1000).
        ci_level: Confidence level (default: 0.95).
        seed: Random seed.

    Returns:
        dict:
            - diff: float point difference AUC_A - AUC_B
            - ci: (lower, upper) 95% CI of the difference
            - fraction_a_better: float (fraction of resamples where AUC_A > AUC_B)
            - is_supported: bool (True if 95% CI strictly excludes 0.0)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score_a = np.asarray(y_score_a, dtype=float)
    y_score_b = np.asarray(y_score_b, dtype=float)

    if not (len(y_true) == len(y_score_a) == len(y_score_b)):
        raise ValueError("Length mismatch between labels and predictions.")

    real_indices = np.where(y_true == 0)[0]
    fake_indices = np.where(y_true == 1)[0]
    n_real = len(real_indices)
    n_fake = len(fake_indices)

    if n_real == 0 or n_fake == 0:
        return {
            "diff": 0.0,
            "ci": (0.0, 0.0),
            "fraction_a_better": 0.5,
            "is_supported": False,
        }

    point_auc_a = safe_roc_auc(y_true, y_score_a)
    point_auc_b = safe_roc_auc(y_true, y_score_b)
    point_diff = point_auc_a - point_auc_b

    rng = np.random.RandomState(seed)
    diffs = np.empty(n_bootstraps, dtype=float)

    alpha = (1.0 - ci_level) / 2.0
    lower_pct = alpha * 100.0
    upper_pct = (1.0 - alpha) * 100.0

    for b in range(n_bootstraps):
        sampled_real = rng.choice(real_indices, size=n_real, replace=True)
        sampled_fake = rng.choice(fake_indices, size=n_fake, replace=True)
        boot_idx = np.concatenate([sampled_real, sampled_fake])

        y_t = y_true[boot_idx]
        auc_a = safe_roc_auc(y_t, y_score_a[boot_idx])
        auc_b = safe_roc_auc(y_t, y_score_b[boot_idx])
        diffs[b] = auc_a - auc_b

    ci_lower = float(np.percentile(diffs, lower_pct))
    ci_upper = float(np.percentile(diffs, upper_pct))
    fraction_a_better = float(np.mean(diffs > 0.0))

    # Supported if CI strictly excludes zero
    is_supported = bool((ci_lower > 0.0) or (ci_upper < 0.0))

    return {
        "diff": point_diff,
        "ci": (ci_lower, ci_upper),
        "fraction_a_better": fraction_a_better,
        "is_supported": is_supported,
    }
