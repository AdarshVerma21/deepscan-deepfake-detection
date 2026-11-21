"""
src/models/fusion.py

Multi-model score fusion for Deepfake Detection:
- (a) Simple Probability Averaging
- (b) Learned Fusion via Logistic Regression on Logits (trained on VAL split only)
- Evaluates AUC, EER, and Accuracy overall and per manipulation method on the TEST split.
"""

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.eval.metrics import report


def probabilities_to_logits(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """
    Converts probabilities in [0, 1] to logits using log(p / (1 - p)).
    Clips probabilities to [eps, 1 - eps] for numerical stability.

    Args:
        probs: Array-like of predicted probabilities.
        eps: Small epsilon for clipping bounds.

    Returns:
        np.ndarray: Logit scores.
    """
    clipped = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def logits_to_probabilities(logits: np.ndarray) -> np.ndarray:
    """
    Converts logits to probabilities using sigmoid: 1 / (1 + exp(-x)).
    """
    logits = np.asarray(logits, dtype=float)
    return 1.0 / (1.0 + np.exp(-logits))


class ProbabilityAverageFusion:
    """
    Ensemble fusion via simple arithmetic mean of predicted probabilities.
    """

    def __init__(self):
        pass

    def fit(self, val_probs: Optional[np.ndarray] = None, val_labels: Optional[np.ndarray] = None):
        """No-op: Average fusion has no learnable parameters."""
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        """
        Computes the average probability across models (axis=1).

        Args:
            probs: 2D array of shape (N_samples, M_models).

        Returns:
            1D array of shape (N_samples,) of fused probabilities.
        """
        probs = np.asarray(probs, dtype=float)
        if probs.ndim == 1:
            return probs
        return np.mean(probs, axis=1)


class LogisticRegressionFusion:
    """
    Learned ensemble fusion via Logistic Regression on Logits.
    Trained strictly on the validation split (VAL scores only).
    """

    def __init__(self, C: float = 1.0, max_iter: int = 1000, random_state: int = 42):
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.model: Optional[LogisticRegression] = None
        self.n_models: int = 0

    def fit(self, val_probs: np.ndarray, val_labels: np.ndarray) -> "LogisticRegressionFusion":
        """
        Fits Logistic Regression on validation logits.

        Args:
            val_probs: 2D array of validation probabilities (N_val, M_models).
            val_labels: 1D array of ground truth labels (N_val,) with 0=real, 1=fake.
        """
        val_probs = np.asarray(val_probs, dtype=float)
        val_labels = np.asarray(val_labels, dtype=int)
        if val_probs.ndim == 1:
            val_probs = val_probs[:, np.newaxis]

        self.n_models = val_probs.shape[1]
        X_val = probabilities_to_logits(val_probs)

        # Check that both classes exist in val
        unique_classes = np.unique(val_labels)
        if len(unique_classes) < 2:
            # Fallback if validation set lacks one class: uniform unit weights
            self.model = None
            return self

        self.model = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
            fit_intercept=True,
        )
        self.model.fit(X_val, val_labels)
        return self

    def predict_proba(self, test_probs: np.ndarray) -> np.ndarray:
        """
        Predicts calibrated fake probabilities on test samples.

        Args:
            test_probs: 2D array of test probabilities (N_test, M_models).

        Returns:
            1D array of shape (N_test,) with fused probabilities.
        """
        test_probs = np.asarray(test_probs, dtype=float)
        if test_probs.ndim == 1:
            test_probs = test_probs[:, np.newaxis]

        if self.model is None:
            # Fallback to mean if not fitted with two classes
            return np.mean(test_probs, axis=1)

        X_test = probabilities_to_logits(test_probs)
        return self.model.predict_proba(X_test)[:, 1]

    def get_coefficients(self, model_names: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Returns model weights and intercept from the fitted Logistic Regression.
        """
        if self.model is None:
            if model_names:
                return {name: 1.0 / len(model_names) for name in model_names}
            return {}

        coefs = self.model.coef_[0]
        intercept = float(self.model.intercept_[0])

        if model_names and len(model_names) == len(coefs):
            res = {name: float(w) for name, w in zip(model_names, coefs)}
        else:
            res = {f"model_{i}": float(w) for i, w in enumerate(coefs)}

        res["intercept"] = intercept
        return res


def load_score_csv(csv_path: Union[str, Path]) -> Dict[str, Dict[str, dict]]:
    """
    Reads a model score CSV file.
    Expected columns: split, video_id, method, label, score.

    Returns:
        dict: {split: {video_id: {'method': str, 'label': int, 'score': float}}}
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Score CSV file not found: {csv_path}")

    data: Dict[str, Dict[str, dict]] = {"val": {}, "test": {}}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row["split"].strip().lower()
            if split not in data:
                data[split] = {}
            vid = row["video_id"].strip()
            data[split][vid] = {
                "method": row["method"].strip(),
                "label": int(row["label"]),
                "score": float(row["score"]),
            }
    return data


def infer_model_name(csv_path: Union[str, Path]) -> str:
    """Infers model name from CSV path filename."""
    stem = Path(csv_path).stem
    if stem.startswith("scores_"):
        return stem[len("scores_"):]
    if stem.startswith("eval_"):
        return stem[len("eval_"):]
    return stem


def align_model_scores(
    csv_paths: List[Union[str, Path]],
    model_names: Optional[List[str]] = None,
) -> Dict[str, any]:
    """
    Reads multiple score CSVs and aligns videos across models for 'val' and 'test' splits.

    Returns:
        Dict containing aligned matrices and metadata:
          - "model_names": List[str]
          - "val_video_ids": List[str]
          - "test_video_ids": List[str]
          - "val_probs": np.ndarray of shape (N_val, M)
          - "val_labels": np.ndarray of shape (N_val,)
          - "val_methods": List[str]
          - "test_probs": np.ndarray of shape (N_test, M)
          - "test_labels": np.ndarray of shape (N_test,)
          - "test_methods": List[str]
    """
    if not csv_paths:
        raise ValueError("At least one score CSV path must be provided.")

    if model_names is None or len(model_names) != len(csv_paths):
        names = [infer_model_name(p) for p in csv_paths]
    else:
        names = list(model_names)

    # Disambiguate duplicate names if any
    seen_names: Dict[str, int] = {}
    unique_names: List[str] = []
    for n in names:
        if n in seen_names:
            seen_names[n] += 1
            unique_names.append(f"{n}_{seen_names[n]}")
        else:
            seen_names[n] = 1
            unique_names.append(n)
    names = unique_names

    all_data = [load_score_csv(p) for p in csv_paths]

    # Find common video IDs across all models
    common_val = set(all_data[0]["val"].keys())
    common_test = set(all_data[0]["test"].keys())
    for d in all_data[1:]:
        common_val &= set(d["val"].keys())
        common_test &= set(d["test"].keys())

    val_vids = sorted(list(common_val))
    test_vids = sorted(list(common_test))

    # Assemble validation arrays
    val_probs = np.zeros((len(val_vids), len(csv_paths)), dtype=float)
    val_labels = np.zeros(len(val_vids), dtype=int)
    val_methods: List[str] = []

    for i, vid in enumerate(val_vids):
        ref = all_data[0]["val"][vid]
        val_labels[i] = ref["label"]
        val_methods.append(ref["method"])
        for m_idx, d in enumerate(all_data):
            val_probs[i, m_idx] = d["val"][vid]["score"]

    # Assemble test arrays
    test_probs = np.zeros((len(test_vids), len(csv_paths)), dtype=float)
    test_labels = np.zeros(len(test_vids), dtype=int)
    test_methods: List[str] = []

    for i, vid in enumerate(test_vids):
        ref = all_data[0]["test"][vid]
        test_labels[i] = ref["label"]
        test_methods.append(ref["method"])
        for m_idx, d in enumerate(all_data):
            test_probs[i, m_idx] = d["test"][vid]["score"]

    return {
        "model_names": names,
        "val_video_ids": val_vids,
        "test_video_ids": test_vids,
        "val_probs": val_probs,
        "val_labels": val_labels,
        "val_methods": val_methods,
        "test_probs": test_probs,
        "test_labels": test_labels,
        "test_methods": test_methods,
    }


def evaluate_scores_by_slice(
    y_scores: np.ndarray,
    y_true: np.ndarray,
    methods: List[str],
    target_methods: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Union[float, int]]]:
    """
    Evaluates predictions across overall test set and per manipulation method:
      - Overall Test: all real test videos vs all fake test videos
      - Per Method: real test videos vs fake test videos of that specific method

    Args:
        y_scores: 1D array of predicted probabilities.
        y_true: 1D array of ground truth labels (0=real, 1=fake).
        methods: List of method names for each test sample.
        target_methods: List of manipulation method names to evaluate.

    Returns:
        Dict mapping slice name -> metric dict (auc, eer, accuracy, counts).
    """
    if target_methods is None:
        target_methods = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]

    # Detect any extra manipulation methods present
    fake_methods = set(m for m, lbl in zip(methods, y_true) if lbl == 1)
    extra_methods = sorted(list(fake_methods - set(target_methods) - {"real"}))
    all_slices = ["Overall Test"] + target_methods + extra_methods

    results: Dict[str, Dict[str, Union[float, int]]] = {}

    for s_name in all_slices:
        if s_name == "Overall Test":
            idx = np.arange(len(y_true))
        else:
            # Real test videos (label == 0) + that method's fake test videos (method == s_name and label == 1)
            idx = np.array([
                i for i, (m, lbl) in enumerate(zip(methods, y_true))
                if lbl == 0 or (lbl == 1 and m.lower() == s_name.lower())
            ])

        if len(idx) == 0:
            continue

        slice_true = y_true[idx]
        slice_scores = y_scores[idx]
        n_real = int(np.sum(slice_true == 0))
        n_fake = int(np.sum(slice_true == 1))

        if n_real > 0 and n_fake > 0:
            rep = report(slice_scores, slice_true)
            results[s_name] = {
                "auc": rep["auc"],
                "eer": rep["eer"],
                "accuracy": rep["accuracy"],
                "total_videos": len(idx),
                "real_videos": n_real,
                "fake_videos": n_fake,
            }
        elif n_real > 0 or n_fake > 0:
            # All real or all fake
            results[s_name] = {
                "auc": 0.5,
                "eer": 0.5,
                "accuracy": float(np.mean(slice_true == (slice_scores >= 0.5))),
                "total_videos": len(idx),
                "real_videos": n_real,
                "fake_videos": n_fake,
            }

    return results
