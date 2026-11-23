#!/usr/bin/env python3
"""
scripts/run_fusion_robust.py

Evaluates multi-model ensemble fusion under image perturbations:
1. For each model in --models, reads its CLEAN VAL scores from --clean-scores-dir
   (default: results/scores_<model>.csv).
2. Fits:
   - Average fusion (arithmetic mean of probabilities)
   - Learned Logistic Regression fusion on VAL logits (regularization parameter C)
3. For each perturbation condition (clean, jpeg_q90, jpeg_q50, jpeg_q30, gaussian_blur_sigma1,
   gaussian_blur_sigma2, gaussian_noise_std0.02, gaussian_noise_std0.05, downscale_x2):
   - Reads the perturbed TEST scores from --robust-scores-dir/<model>_<condition>.csv
   - Evaluates the AUC on the perturbed TEST set for:
     * Each individual model
     * Simple Average Fusion
     * Learned Logistic Regression Fusion
4. Prints a formatted ASCII comparison table:
   - Rows: each single model, average fusion, learned fusion
   - Columns: perturbation conditions
   - Metric: AUC
5. Saves the complete evaluation matrix to results/robustness_fusion.json.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.fusion import (
    ProbabilityAverageFusion,
    LogisticRegressionFusion,
    probabilities_to_logits,
)
from src.eval.metrics import report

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

DEFAULT_MODELS = ["legacy_xception", "efficientnet_b4", "convnext_tiny"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate multi-model ensemble fusion under visual perturbation conditions."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="List of model names to include in fusion (default: legacy_xception, efficientnet_b4, convnext_tiny).",
    )
    parser.add_argument(
        "--clean-scores-dir",
        "--clean_scores_dir",
        type=str,
        default="results",
        help="Directory containing clean scores CSVs named scores_<model>.csv (default: results).",
    )
    parser.add_argument(
        "--robust-scores-dir",
        "--robust_scores_dir",
        type=str,
        default="results/robust_scores",
        help="Directory containing robust scores CSVs named <model>_<condition>.csv (default: results/robust_scores).",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=PERTURBATION_CONDITIONS,
        help="List of perturbation conditions to evaluate.",
    )
    parser.add_argument(
        "--output-json",
        "--output_json",
        type=str,
        default="results/robustness_fusion.json",
        help="Path to save robustness fusion JSON (default: results/robustness_fusion.json).",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=1.0,
        help="Regularization strength C for Logistic Regression (default: 1.0).",
    )
    return parser.parse_args()


def load_score_csv(csv_path: str) -> Dict[str, dict]:
    """Reads a score CSV (columns: split, video_id, method, label, score) into a dict keyed by video_id."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Score CSV file not found: {csv_path}")

    records = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid = row["video_id"]
            records[vid] = {
                "split": row["split"],
                "video_id": vid,
                "method": row["method"],
                "label": int(row["label"]),
                "score": float(row["score"]),
            }
    return records


def align_val_scores(models: List[str], clean_scores_dir: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Loads and aligns the clean validation scores across all models."""
    model_val_dicts = []
    for m in models:
        csv_file = Path(clean_scores_dir) / f"scores_{m}.csv"
        recs = load_score_csv(str(csv_file))
        # Filter for val split
        val_recs = {k: v for k, v in recs.items() if v["split"] == "val"}
        if len(val_recs) == 0:
            raise ValueError(f"No validation split rows found in {csv_file}")
        model_val_dicts.append(val_recs)

    # Intersect common video IDs
    common_vids = set(model_val_dicts[0].keys())
    for d in model_val_dicts[1:]:
        common_vids &= set(d.keys())

    sorted_vids = sorted(list(common_vids))
    if len(sorted_vids) == 0:
        raise ValueError("No common validation video IDs found across models.")

    val_probs = np.zeros((len(sorted_vids), len(models)), dtype=float)
    val_labels = np.zeros(len(sorted_vids), dtype=int)

    for i, vid in enumerate(sorted_vids):
        val_labels[i] = model_val_dicts[0][vid]["label"]
        for j, m_dict in enumerate(model_val_dicts):
            val_probs[i, j] = m_dict[vid]["score"]

    return val_probs, val_labels, sorted_vids


def align_test_scores_for_condition(
    models: List[str], condition: str, robust_scores_dir: str
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Loads and aligns the test scores for a given condition across all models."""
    model_test_dicts = []
    for m in models:
        csv_file = Path(robust_scores_dir) / f"{m}_{condition}.csv"
        recs = load_score_csv(str(csv_file))
        # Filter for test split
        test_recs = {k: v for k, v in recs.items() if v["split"] == "test"}
        if len(test_recs) == 0:
            raise ValueError(f"No test split rows found in {csv_file}")
        model_test_dicts.append(test_recs)

    # Intersect common video IDs
    common_vids = set(model_test_dicts[0].keys())
    for d in model_test_dicts[1:]:
        common_vids &= set(d.keys())

    sorted_vids = sorted(list(common_vids))
    if len(sorted_vids) == 0:
        raise ValueError(f"No common test video IDs found across models for condition: {condition}")

    test_probs = np.zeros((len(sorted_vids), len(models)), dtype=float)
    test_labels = np.zeros(len(sorted_vids), dtype=int)
    test_methods = []

    for i, vid in enumerate(sorted_vids):
        test_labels[i] = model_test_dicts[0][vid]["label"]
        test_methods.append(model_test_dicts[0][vid]["method"])
        for j, m_dict in enumerate(model_test_dicts):
            test_probs[i, j] = m_dict[vid]["score"]

    return test_probs, test_labels, sorted_vids, test_methods


def compute_auc_safe(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    try:
        rep = report(y_score, y_true)
        return rep.get("auc")
    except Exception:
        return None


def main():
    args = parse_args()

    print("=" * 80)
    print(" DeepScan: Robust Multi-Model Score Fusion Benchmark")
    print("=" * 80)
    print(f"Models ({len(args.models)}): {', '.join(args.models)}")
    print(f"Clean Scores Dir  : {args.clean_scores_dir}")
    print(f"Robust Scores Dir : {args.robust_scores_dir}")
    print(f"Conditions ({len(args.conditions)}): {', '.join(args.conditions)}")
    print(f"Output JSON       : {args.output_json}")
    print(f"Logistic Reg C    : {args.c}")

    # 1. Fit Ensembles on Clean Validation Scores
    print("\nLoading clean validation scores and training fusion calibrators...")
    val_probs, val_labels, val_vids = align_val_scores(args.models, args.clean_scores_dir)
    print(f"Validation alignment: {len(val_vids)} videos ({int(np.sum(val_labels == 0))} Real, {int(np.sum(val_labels == 1))} Fake).")

    avg_fusion = ProbabilityAverageFusion().fit(val_probs, val_labels)
    lr_fusion = LogisticRegressionFusion(C=args.c, random_state=42).fit(val_probs, val_labels)

    coef_summary = lr_fusion.get_coefficients(model_names=args.models)
    print("Learned Logistic Regression Weights (trained on clean VAL logits):")
    for m_name in args.models:
        w = coef_summary.get(m_name, 0.0)
        print(f"  - {m_name:<20}: {w:+.4f}")
    print(f"  - {'intercept':<20}: {coef_summary.get('intercept', 0.0):+.4f}")

    # 2. Evaluate each condition
    row_names = list(args.models) + ["average_fusion", "learned_fusion"]
    # auc_matrix[row_name][condition] = auc
    auc_matrix: Dict[str, Dict[str, Optional[float]]] = {r: {} for r in row_names}
    full_report: Dict[str, dict] = {
        "models": args.models,
        "fusion_weights": coef_summary,
        "conditions": {},
    }

    for cond in args.conditions:
        test_probs, test_labels, test_vids, test_methods = align_test_scores_for_condition(
            args.models, cond, args.robust_scores_dir
        )

        cond_report = {
            "num_test_videos": len(test_vids),
            "real_videos": int(np.sum(test_labels == 0)),
            "fake_videos": int(np.sum(test_labels == 1)),
            "models": {},
        }

        # Single models
        for j, m_name in enumerate(args.models):
            m_scores = test_probs[:, j]
            m_auc = compute_auc_safe(test_labels, m_scores)
            auc_matrix[m_name][cond] = m_auc
            m_rep = report(test_labels, m_scores)
            cond_report["models"][m_name] = m_rep

        # Average fusion
        fused_avg = avg_fusion.predict_proba(test_probs)
        avg_auc = compute_auc_safe(test_labels, fused_avg)
        auc_matrix["average_fusion"][cond] = avg_auc
        cond_report["models"]["average_fusion"] = report(test_labels, fused_avg)

        # Learned fusion
        fused_lr = lr_fusion.predict_proba(test_probs)
        lr_auc = compute_auc_safe(test_labels, fused_lr)
        auc_matrix["learned_fusion"][cond] = lr_auc
        cond_report["models"]["learned_fusion"] = report(test_labels, fused_lr)

        full_report["conditions"][cond] = cond_report

    # 3. Print Structured Comparison Table
    print("\n" + "=" * 115)
    print(" Robustness Evaluation AUC Matrix Across Perturbation Conditions")
    print("=" * 115)

    # Header
    col_headers = [f"{c[:10]:>10}" for c in args.conditions]
    header_line = f"{'Model / Ensemble':<22} | " + " | ".join(col_headers)
    print(header_line)
    print("-" * len(header_line))

    for r_name in row_names:
        row_vals = []
        for cond in args.conditions:
            val = auc_matrix[r_name].get(cond)
            row_vals.append(f"{val:.4f}" if val is not None else "   N/A    ")
        row_str = f"{r_name:<22} | " + " | ".join([f"{v:>10}" for v in row_vals])
        print(row_str)

    print("=" * 115)

    # 4. Save results JSON
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    full_report["auc_matrix"] = auc_matrix
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print(f"\nSaved robustness fusion evaluation to: {args.output_json}")


if __name__ == "__main__":
    main()
