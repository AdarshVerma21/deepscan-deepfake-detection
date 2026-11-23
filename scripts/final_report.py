"""
scripts/final_report.py

Generates the comprehensive final evaluation report for DeepScan:
1. Main in-domain benchmark (legacy_xception, efficientnet_b4, Average Fusion, Logistic Regression Fusion fit on VAL).
2. Per-fold cross-manipulation benchmark (NeuralTextures, Deepfakes, FaceSwap, Face2Face).
3. Paired-bootstrap hypothesis testing (Learned Fusion vs best single model).
4. Robustness under perturbations (if robust scores exist).
5. Exports tables in CSV, Markdown (.md), and LaTeX (.tex) formats, plus summary.json.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.bootstrap import bootstrap_ci, paired_bootstrap_auc_diff
from src.models.fusion import (
    load_score_csv,
    ProbabilityAverageFusion,
    LogisticRegressionFusion,
)

MODELS = ["legacy_xception", "efficientnet_b4"]
FOLDS = ["NeuralTextures", "Deepfakes", "FaceSwap", "Face2Face"]
MANIPULATION_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
ROBUST_CONDITIONS = [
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


def format_ci(point: float, ci: Tuple[float, float], decimals: int = 3) -> str:
    """Formats point estimate and 95% CI: e.g. '0.985 (0.972, 0.994)'"""
    fmt = f"{{:.{decimals}f}} ({{:.{decimals}f}}, {{:.{decimals}f}})"
    return fmt.format(point, ci[0], ci[1])


def save_tables(
    headers: List[str],
    rows: List[List[str]],
    base_path: Path,
    caption: str = "",
):
    """Saves a table as .csv, .md, and .tex files."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    csv_file = base_path.with_suffix(".csv")
    md_file = base_path.with_suffix(".md")
    tex_file = base_path.with_suffix(".tex")

    # 1. CSV
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    # 2. Markdown
    col_widths = [max(len(h), max((len(r[i]) for r in rows), default=0)) for i, h in enumerate(headers)]
    header_line = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * col_widths[i] for i in range(len(headers))) + " |"
    data_lines = [
        "| " + " | ".join(r[i].ljust(col_widths[i]) for i in range(len(headers))) + " |"
        for r in rows
    ]
    md_content = "\n".join([f"### {caption}" if caption else "", header_line, sep_line] + data_lines) + "\n"
    with open(md_file, "w", encoding="utf-8") as f:
        f.write(md_content)

    # 3. LaTeX
    align = "l" + "c" * (len(headers) - 1)
    tex_rows = [" & ".join(r) + " \\\\" for r in rows]
    tex_content = (
        f"% {caption}\n"
        f"\\begin{{table}}[htbp]\n"
        f"\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\begin{{tabular}}{{{align}}}\n"
        f"\\hline\n"
        f"{' & '.join(headers)} \\\\\n"
        f"\\hline\n"
        + "\n".join(tex_rows) + "\n"
        f"\\hline\n"
        f"\\end{{tabular}}\n"
        f"\\end{{table}}\n"
    )
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write(tex_content)


def align_two_models_data(
    data_m1: Dict[str, Dict[str, dict]],
    data_m2: Dict[str, Dict[str, dict]],
    split: str,
) -> Optional[Dict[str, Any]]:
    """Aligns video scores for two models on a specific split ('val' or 'test')."""
    split_m1 = data_m1.get(split, {})
    split_m2 = data_m2.get(split, {})

    common_vids = sorted(set(split_m1.keys()) & set(split_m2.keys()))
    if not common_vids:
        return None

    y_true = np.array([split_m1[v]["label"] for v in common_vids], dtype=int)
    scores_m1 = np.array([split_m1[v]["score"] for v in common_vids], dtype=float)
    scores_m2 = np.array([split_m2[v]["score"] for v in common_vids], dtype=float)
    methods = [split_m1[v]["method"] for v in common_vids]

    return {
        "vids": common_vids,
        "y_true": y_true,
        "scores_m1": scores_m1,
        "scores_m2": scores_m2,
        "methods": methods,
    }


def compute_eval_package(
    val_aligned: Dict[str, Any],
    test_aligned: Dict[str, Any],
    model_names: List[str] = MODELS,
) -> Dict[str, Any]:
    """
    Fits fusions on VAL and computes test predictions for single models and fusions.
    Returns dictionary of predicted scores and ground truth labels.
    """
    X_val = np.column_stack([val_aligned["scores_m1"], val_aligned["scores_m2"]])
    y_val = val_aligned["y_true"]

    X_test = np.column_stack([test_aligned["scores_m1"], test_aligned["scores_m2"]])
    y_test = test_aligned["y_true"]

    # Fusions
    avg_fusion = ProbabilityAverageFusion().fit(X_val, y_val)
    lr_fusion = LogisticRegressionFusion().fit(X_val, y_val)

    scores_avg = avg_fusion.predict_proba(X_test)
    scores_lr = lr_fusion.predict_proba(X_test)

    return {
        "y_test": y_test,
        "methods": test_aligned["methods"],
        "scores": {
            model_names[0]: test_aligned["scores_m1"],
            model_names[1]: test_aligned["scores_m2"],
            "Probability Average": scores_avg,
            "Logistic Regression": scores_lr,
        },
        "lr_coefs": lr_fusion.get_coefficients(model_names),
    }


def main():
    parser = argparse.ArgumentParser(description="DeepScan: Generate Publication-Grade Final Report and Benchmark Tables")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory containing score CSVs.")
    parser.add_argument("--output-dir", type=str, default="results/final", help="Directory to save final tables.")
    parser.add_argument("--n-bootstraps", type=int, default=1000, help="Number of bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_json: Dict[str, Any] = {
        "models": MODELS,
        "main_run": {},
        "holdouts": {},
        "hypothesis_tests": {},
        "robustness": {},
    }

    print("=" * 80)
    print(" DeepScan: Publication-Grade Final Evaluation Report")
    print(f" Source Directory : {results_dir}")
    print(f" Output Directory : {output_dir}")
    print(f" Models Included  : {', '.join(MODELS)}")
    print(f" Bootstrap Resamples: {args.n_bootstraps} (Seed: {args.seed})")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 1. Main In-Domain Benchmark Table
    # -------------------------------------------------------------------------
    main_m1_path = results_dir / f"scores_{MODELS[0]}.csv"
    main_m2_path = results_dir / f"scores_{MODELS[1]}.csv"

    main_table_rows = []
    main_headers = ["Model / Method", "Overall AUC (95% CI)", "Overall EER (95% CI)"] + [
        f"{m} AUC (95% CI)" for m in MANIPULATION_METHODS
    ]

    if not main_m1_path.exists() or not main_m2_path.exists():
        missing = [str(p) for p in [main_m1_path, main_m2_path] if not p.exists()]
        print(f"\n[Warning] Main score CSVs missing: {', '.join(missing)}. Skipping main table.")
    else:
        print("\n--> Processing Main In-Domain Benchmark...")
        data_m1 = load_score_csv(main_m1_path)
        data_m2 = load_score_csv(main_m2_path)

        val_aligned = align_two_models_data(data_m1, data_m2, "val")
        test_aligned = align_two_models_data(data_m1, data_m2, "test")

        if not val_aligned or not test_aligned:
            print("[Warning] Could not align val/test splits for main runs.")
        else:
            package = compute_eval_package(val_aligned, test_aligned, MODELS)
            y_test = package["y_test"]
            methods = package["methods"]

            best_single_name = None
            best_single_auc = -1.0

            for name, scores in package["scores"].items():
                ci_res = bootstrap_ci(y_test, scores, n_bootstraps=args.n_bootstraps, seed=args.seed)
                auc_str = format_ci(ci_res["auc"], ci_res["auc_ci"])
                eer_str = format_ci(ci_res["eer"], ci_res["eer_ci"])

                if name in MODELS and ci_res["auc"] > best_single_auc:
                    best_single_auc = ci_res["auc"]
                    best_single_name = name

                per_method_strs = []
                method_dict = {}
                for m in MANIPULATION_METHODS:
                    # Select real samples (label 0) and fake samples of method m
                    m_idx = [i for i, (lbl, meth) in enumerate(zip(y_test, methods)) if lbl == 0 or meth == m]
                    y_m = y_test[m_idx]
                    s_m = scores[m_idx]
                    if len(np.unique(y_m)) == 2:
                        m_ci = bootstrap_ci(y_m, s_m, n_bootstraps=args.n_bootstraps, seed=args.seed)
                        m_str = format_ci(m_ci["auc"], m_ci["auc_ci"])
                        method_dict[m] = {"auc": m_ci["auc"], "ci": m_ci["auc_ci"]}
                    else:
                        m_str = "N/A"
                        method_dict[m] = None
                    per_method_strs.append(m_str)

                main_table_rows.append([name, auc_str, eer_str] + per_method_strs)
                summary_json["main_run"][name] = {
                    "overall_auc": ci_res["auc"],
                    "overall_auc_ci": ci_res["auc_ci"],
                    "overall_eer": ci_res["eer"],
                    "overall_eer_ci": ci_res["eer_ci"],
                    "per_method": method_dict,
                }

            save_tables(main_headers, main_table_rows, output_dir / "main_table", "Main In-Domain Deepfake Detection Benchmark")
            print(f"Saved: {output_dir / 'main_table.csv'}, .md, .tex")

            # Paired Bootstrap: Learned Fusion vs Best Single Model
            if best_single_name:
                diff_res = paired_bootstrap_auc_diff(
                    y_test,
                    package["scores"]["Logistic Regression"],
                    package["scores"][best_single_name],
                    n_bootstraps=args.n_bootstraps,
                    seed=args.seed,
                )
                status_str = "supported" if diff_res["is_supported"] else "not statistically distinguishable"
                print(f"\n[Hypothesis Test: Main Benchmark]")
                print(f"  Learned Fusion vs Best Single ({best_single_name}):")
                print(f"  AUC Difference : {diff_res['diff']:+.4f} (95% CI: [{diff_res['ci'][0]:+.4f}, {diff_res['ci'][1]:+.4f}])")
                print(f"  Fraction Better: {diff_res['fraction_a_better'] * 100:.1f}%")
                print(f"  Result         : {status_str}")
                summary_json["hypothesis_tests"]["main"] = {
                    "best_single": best_single_name,
                    "diff": diff_res["diff"],
                    "ci": diff_res["ci"],
                    "fraction_fusion_better": diff_res["fraction_a_better"],
                    "conclusion": status_str,
                }

    # -------------------------------------------------------------------------
    # 2. Per-Fold Cross-Manipulation Benchmark Table
    # -------------------------------------------------------------------------
    print("\n--> Processing Cross-Manipulation Holdout Benchmark...")
    holdout_headers = ["Fold (Held-Out)", "Model / Method", "Held-Out AUC (95% CI)", "Seen AUC (95% CI)", "Overall AUC (95% CI)"]
    holdout_rows = []

    fold_metrics_for_mean: Dict[str, Dict[str, List[float]]] = {
        m: {"held_out": [], "seen": [], "overall": []}
        for m in (MODELS + ["Probability Average", "Logistic Regression"])
    }
    valid_folds_count = 0

    for fold in FOLDS:
        m1_path = results_dir / f"scores_{MODELS[0]}_holdout_{fold}.csv"
        m2_path = results_dir / f"scores_{MODELS[1]}_holdout_{fold}.csv"

        if not m1_path.exists() or not m2_path.exists():
            missing = [str(p.name) for p in [m1_path, m2_path] if not p.exists()]
            print(f"  [Skip Fold] {fold}: Missing file(s): {', '.join(missing)}")
            continue

        print(f"  [Evaluating Fold] {fold}...")
        data_m1 = load_score_csv(m1_path)
        data_m2 = load_score_csv(m2_path)

        val_aligned = align_two_models_data(data_m1, data_m2, "val")
        test_aligned = align_two_models_data(data_m1, data_m2, "test")

        if not val_aligned or not test_aligned:
            print(f"  [Warning] {fold}: Could not align val/test splits.")
            continue

        valid_folds_count += 1
        package = compute_eval_package(val_aligned, test_aligned, MODELS)
        y_test = package["y_test"]
        methods = package["methods"]

        # Indices for held-out vs seen
        heldout_idx = [i for i, (lbl, meth) in enumerate(zip(y_test, methods)) if lbl == 0 or meth == fold]
        seen_idx = [i for i, (lbl, meth) in enumerate(zip(y_test, methods)) if lbl == 0 or meth != fold]

        y_held = y_test[heldout_idx]
        y_seen = y_test[seen_idx]

        best_single_name = None
        best_single_auc = -1.0

        summary_json["holdouts"][fold] = {}

        for name, scores in package["scores"].items():
            # Overall
            ov_ci = bootstrap_ci(y_test, scores, n_bootstraps=args.n_bootstraps, seed=args.seed)
            # Held-out
            ho_ci = bootstrap_ci(y_held, scores[heldout_idx], n_bootstraps=args.n_bootstraps, seed=args.seed)
            # Seen
            sn_ci = bootstrap_ci(y_seen, scores[seen_idx], n_bootstraps=args.n_bootstraps, seed=args.seed)

            fold_metrics_for_mean[name]["held_out"].append(ho_ci["auc"])
            fold_metrics_for_mean[name]["seen"].append(sn_ci["auc"])
            fold_metrics_for_mean[name]["overall"].append(ov_ci["auc"])

            if name in MODELS and ho_ci["auc"] > best_single_auc:
                best_single_auc = ho_ci["auc"]
                best_single_name = name

            holdout_rows.append([
                fold,
                name,
                format_ci(ho_ci["auc"], ho_ci["auc_ci"]),
                format_ci(sn_ci["auc"], sn_ci["seen_ci"] if "seen_ci" in sn_ci else sn_ci["auc_ci"]),
                format_ci(ov_ci["auc"], ov_ci["auc_ci"]),
            ])

            summary_json["holdouts"][fold][name] = {
                "heldout_auc": ho_ci["auc"],
                "heldout_ci": ho_ci["auc_ci"],
                "seen_auc": sn_ci["auc"],
                "seen_ci": sn_ci["auc_ci"],
                "overall_auc": ov_ci["auc"],
                "overall_ci": ov_ci["auc_ci"],
            }

        # Paired bootstrap on HELD-OUT test videos
        if best_single_name:
            diff_res = paired_bootstrap_auc_diff(
                y_held,
                package["scores"]["Logistic Regression"][heldout_idx],
                package["scores"][best_single_name][heldout_idx],
                n_bootstraps=args.n_bootstraps,
                seed=args.seed,
            )
            status_str = "supported" if diff_res["is_supported"] else "not statistically distinguishable"
            print(f"    Paired Test (Held-Out {fold}): Learned Fusion vs {best_single_name}: Diff={diff_res['diff']:+.4f} (95% CI: [{diff_res['ci'][0]:+.4f}, {diff_res['ci'][1]:+.4f}]) -> {status_str}")
            summary_json["hypothesis_tests"][f"holdout_{fold}"] = {
                "best_single": best_single_name,
                "diff": diff_res["diff"],
                "ci": diff_res["ci"],
                "fraction_fusion_better": diff_res["fraction_a_better"],
                "conclusion": status_str,
            }

    # Mean over folds (if >= 2 folds valid)
    if valid_folds_count >= 2:
        for name in (MODELS + ["Probability Average", "Logistic Regression"]):
            m_ho = float(np.mean(fold_metrics_for_mean[name]["held_out"]))
            m_sn = float(np.mean(fold_metrics_for_mean[name]["seen"]))
            m_ov = float(np.mean(fold_metrics_for_mean[name]["overall"]))
            holdout_rows.append([
                "Mean over Folds",
                name,
                f"{m_ho:.3f}",
                f"{m_sn:.3f}",
                f"{m_ov:.3f}",
            ])

    if holdout_rows:
        save_tables(holdout_headers, holdout_rows, output_dir / "holdout_table", "Cross-Manipulation Hold-Out Evaluation")
        print(f"Saved: {output_dir / 'holdout_table.csv'}, .md, .tex")
    else:
        print("[Info] No holdout score files found yet.")

    # -------------------------------------------------------------------------
    # 3. Robustness Benchmark Table (Optional)
    # -------------------------------------------------------------------------
    robust_scores_dir = results_dir / "robust_scores"
    robust_headers = ["Model / Method"] + [cond.replace("_", " ").title() for cond in ROBUST_CONDITIONS]
    robust_rows = []

    has_robust = robust_scores_dir.exists() and any(robust_scores_dir.glob("*.csv"))
    if has_robust and main_m1_path.exists() and main_m2_path.exists():
        print("\n--> Processing Robustness Benchmark under Perturbations...")
        # Fit fusions on clean val
        data_m1 = load_score_csv(main_m1_path)
        data_m2 = load_score_csv(main_m2_path)
        val_aligned = align_two_models_data(data_m1, data_m2, "val")
        if val_aligned:
            X_val = np.column_stack([val_aligned["scores_m1"], val_aligned["scores_m2"]])
            y_val = val_aligned["y_true"]
            lr_fusion = LogisticRegressionFusion().fit(X_val, y_val)
            avg_fusion = ProbabilityAverageFusion().fit(X_val, y_val)

            cond_scores: Dict[str, Dict[str, float]] = {
                name: {} for name in (MODELS + ["Probability Average", "Logistic Regression"])
            }

            for cond in ROBUST_CONDITIONS:
                p1 = robust_scores_dir / f"{MODELS[0]}_{cond}.csv"
                p2 = robust_scores_dir / f"{MODELS[1]}_{cond}.csv"
                if p1.exists() and p2.exists():
                    d1 = load_score_csv(p1)
                    d2 = load_score_csv(p2)
                    test_aligned = align_two_models_data(d1, d2, "test")
                    if test_aligned:
                        y_t = test_aligned["y_true"]
                        s1 = test_aligned["scores_m1"]
                        s2 = test_aligned["scores_m2"]
                        X_t = np.column_stack([s1, s2])

                        cond_scores[MODELS[0]][cond] = float(bootstrap_ci(y_t, s1, n_bootstraps=200, seed=args.seed)["auc"])
                        cond_scores[MODELS[1]][cond] = float(bootstrap_ci(y_t, s2, n_bootstraps=200, seed=args.seed)["auc"])
                        cond_scores["Probability Average"][cond] = float(bootstrap_ci(y_t, avg_fusion.predict_proba(X_t), n_bootstraps=200, seed=args.seed)["auc"])
                        cond_scores["Logistic Regression"][cond] = float(bootstrap_ci(y_t, lr_fusion.predict_proba(X_t), n_bootstraps=200, seed=args.seed)["auc"])

            for name in (MODELS + ["Probability Average", "Logistic Regression"]):
                row = [name]
                for cond in ROBUST_CONDITIONS:
                    val = cond_scores[name].get(cond)
                    row.append(f"{val:.3f}" if val is not None else "N/A")
                robust_rows.append(row)

            if robust_rows:
                save_tables(robust_headers, robust_rows, output_dir / "robustness_table", "Robustness Under Visual Perturbations (AUC)")
                print(f"Saved: {output_dir / 'robustness_table.csv'}, .md, .tex")
                summary_json["robustness"] = cond_scores

    # Save summary JSON
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    print(f"Saved: {output_dir / 'summary.json'}")

    print("\n" + "=" * 80)
    print(" Final Report Generation Completed Successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
