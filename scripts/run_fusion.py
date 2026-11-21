#!/usr/bin/env python3
"""
scripts/run_fusion.py

Ensemble score fusion across multiple deepfake detection models:
1. Reads per-video score CSVs (columns: split, video_id, method, label, score).
2. Fits:
   (a) Simple probability averaging
   (b) Logistic regression on logits using the VAL split scores only
3. Evaluates AUC, EER, and Accuracy on the TEST split:
   - Overall Test
   - Per manipulation method (Real test videos vs that method's fake test videos)
4. Displays comparison tables (individual models, average fusion, learned fusion).
5. Saves results to results/fusion.json.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.fusion import (
    align_model_scores,
    evaluate_scores_by_slice,
    ProbabilityAverageFusion,
    LogisticRegressionFusion,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ensemble score fusion for Deepfake Detection (Average & Learned Logistic Regression)."
    )
    parser.add_argument(
        "scores",
        nargs="+",
        help="Paths to per-video score CSV files from different models (e.g. results/scores_legacy_xception.csv results/scores_efficientnet_b4.csv).",
    )
    parser.add_argument(
        "--model-names",
        "--model_names",
        nargs="*",
        default=None,
        help="Optional custom names for each model corresponding to the score CSVs.",
    )
    parser.add_argument(
        "--output-json",
        "--output_json",
        type=str,
        default="results/fusion.json",
        help="Path to save evaluation summary JSON (default: results/fusion.json).",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=1.0,
        help="Regularization strength C for LogisticRegression (default: 1.0).",
    )
    return parser.parse_args()


def format_table_row(name: str, slice_name: str, res: dict) -> str:
    auc_str = f"{res['auc']:.4f}" if "auc" in res else "N/A"
    eer_str = f"{res['eer']:.4f}" if "eer" in res else "N/A"
    acc_str = f"{res['accuracy']:.4f}" if "accuracy" in res else "N/A"
    vids_str = f"{res['total_videos']} ({res['real_videos']}R / {res['fake_videos']}F)"
    return f"{name:<30} | {slice_name:<18} | {auc_str:<8} | {eer_str:<8} | {acc_str:<8} | {vids_str}"


def main():
    args = parse_args()

    print("=" * 80)
    print(" DeepScan: Multi-Model Score Fusion (Validation-Calibrated Ensemble)")
    print("=" * 80)
    print(f"Input Score CSVs ({len(args.scores)}):")
    for s_path in args.scores:
        print(f"  - {s_path}")
    print(f"Output JSON     : {args.output_json}")
    print(f"LogReg C Param  : {args.c}")

    # 1. Load and Align Model Scores
    aligned = align_model_scores(args.scores, model_names=args.model_names)
    model_names = aligned["model_names"]
    val_probs = aligned["val_probs"]
    val_labels = aligned["val_labels"]
    test_probs = aligned["test_probs"]
    test_labels = aligned["test_labels"]
    test_methods = aligned["test_methods"]

    n_val_real = int(np.sum(val_labels == 0))
    n_val_fake = int(np.sum(val_labels == 1))
    n_test_real = int(np.sum(test_labels == 0))
    n_test_fake = int(np.sum(test_labels == 1))

    print("\nAligned Dataset Summary:")
    print(f"  Models ({len(model_names)})  : {', '.join(model_names)}")
    print(f"  Val Split Videos : {len(val_labels)} total ({n_val_real} real, {n_val_fake} fake)")
    print(f"  Test Split Videos: {len(test_labels)} total ({n_test_real} real, {n_test_fake} fake)")

    # 2. Fit Fusion Models on VAL split
    print("\nFitting Fusion Strategies on VAL Split:")

    # (a) Simple Probability Average (no-op fit)
    avg_fusion = ProbabilityAverageFusion()
    avg_fusion.fit(val_probs, val_labels)
    print("  [1/2] Probability Average: Ready (equal 1/M weights)")

    # (b) Logistic Regression on Logits (trained on VAL only)
    lr_fusion = LogisticRegressionFusion(C=args.c)
    lr_fusion.fit(val_probs, val_labels)
    coef_dict = lr_fusion.get_coefficients(model_names)
    print(f"  [2/2] Logistic Regression on Logits fitted on {len(val_labels)} val videos:")
    for m_name in model_names:
        w = coef_dict.get(m_name, 0.0)
        print(f"        * Weight ({m_name:<20}): {w:+.4f}")
    print(f"        * Intercept (Bias)         : {coef_dict.get('intercept', 0.0):+.4f}")

    # 3. Generate Predictions on TEST split
    predictions: Dict[str, np.ndarray] = {}

    # Individual models
    for m_idx, m_name in enumerate(model_names):
        predictions[m_name] = test_probs[:, m_idx]

    # Probability Averaging
    predictions["Average Fusion"] = avg_fusion.predict_proba(test_probs)

    # Learned Logistic Regression Fusion
    predictions["Learned Fusion"] = lr_fusion.predict_proba(test_probs)

    # 4. Evaluate Metrics on TEST Split: Overall and Per Manipulation Method
    all_results: Dict[str, Dict[str, dict]] = {}
    for pred_name, scores in predictions.items():
        slice_metrics = evaluate_scores_by_slice(
            y_scores=scores,
            y_true=test_labels,
            methods=test_methods,
        )
        all_results[pred_name] = slice_metrics

    # 5. Display Comprehensive Comparison Table
    print("\n" + "=" * 94)
    print(f"{'Model / Fusion Strategy':<30} | {'Slice':<18} | {'AUC':<8} | {'EER':<8} | {'Accuracy':<8} | {'Videos (R / F)'}")
    print("-" * 94)

    # Single models first
    for m_name in model_names:
        for slice_name, res in all_results[m_name].items():
            print(format_table_row(m_name, slice_name, res))
        print("-" * 94)

    # Ensemble fusions
    for ensemble_name in ["Average Fusion", "Learned Fusion"]:
        for slice_name, res in all_results[ensemble_name].items():
            print(format_table_row(ensemble_name, slice_name, res))
        print("-" * 94)

    # 6. Display Compact Summary Table of AUC across slices
    slices = list(all_results["Average Fusion"].keys())
    header_slices = " | ".join([f"{s[:14]:<14}" for s in slices])
    print("\n" + "=" * 94)
    print(f"{'Model / Strategy':<30} | {header_slices}")
    print("-" * 94)

    all_systems = model_names + ["Average Fusion", "Learned Fusion"]
    for sys_name in all_systems:
        row_str = f"{sys_name:<30} | "
        vals = []
        for s in slices:
            val = all_results[sys_name].get(s, {}).get("auc", 0.5)
            vals.append(f"{val:<14.4f}")
        row_str += " | ".join(vals)
        print(row_str)
        if sys_name == model_names[-1]:
            print("-" * 94)
    print("=" * 94)

    # 7. Save Results to JSON
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    json_payload = {
        "models": model_names,
        "input_csvs": [str(Path(p).resolve()) for p in args.scores],
        "val_samples": {
            "total_videos": len(val_labels),
            "real_videos": n_val_real,
            "fake_videos": n_val_fake,
        },
        "test_samples": {
            "total_videos": len(test_labels),
            "real_videos": n_test_real,
            "fake_videos": n_test_fake,
        },
        "logistic_regression_coefficients": coef_dict,
        "results": all_results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    print(f"\nFusion results successfully saved to: {out_path.resolve()}\n")


if __name__ == "__main__":
    main()
