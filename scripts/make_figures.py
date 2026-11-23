"""
scripts/make_figures.py

Generates publication-quality PDF and high-res PNG figures for the DeepScan paper:
1. fig_main_benchmark: In-domain AUC performance with 95% bootstrap CIs across methods.
2. fig_holdout_generalization: Cross-manipulation generalization (Held-out vs Seen AUC).
3. fig_robustness_curves: Degradation curves across visual perturbations.
"""

import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Set publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

OUTPUT_DIR = Path("results/final")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_DIR / "summary.json", "r", encoding="utf-8") as f:
    summary = json.load(f)

# Colors
COLORS = {
    "legacy_xception": "#1f77b4",        # Blue
    "efficientnet_b4": "#ff7f0e",        # Orange
    "Probability Average": "#2ca02c",    # Green
    "Logistic Regression": "#d62728",    # Red
}

DISPLAY_NAMES = {
    "legacy_xception": "Legacy Xception",
    "efficientnet_b4": "EfficientNet-B4",
    "Probability Average": "Average Fusion",
    "Logistic Regression": "Learned Fusion (LR)",
}

# ==============================================================================
# Figure 1: Main In-Domain Benchmark (with 95% Bootstrap CIs)
# ==============================================================================
def plot_main_benchmark():
    main_data = summary["main_run"]
    models = ["legacy_xception", "efficientnet_b4", "Probability Average", "Logistic Regression"]
    slices = ["Overall", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    
    n_slices = len(slices)
    n_models = len(models)
    x = np.arange(n_slices)
    width = 0.18
    
    fig, ax = plt.subplots(figsize=(10, 5.5))
    
    for i, m in enumerate(models):
        m_data = main_data[m]
        aucs = []
        err_low = []
        err_high = []
        
        # Overall
        ov_auc = m_data["overall_auc"]
        ov_ci = m_data["overall_auc_ci"]
        aucs.append(ov_auc)
        err_low.append(ov_auc - ov_ci[0])
        err_high.append(ov_ci[1] - ov_auc)
        
        # Slices
        for s in slices[1:]:
            s_auc = m_data["per_method"][s]["auc"]
            s_ci = m_data["per_method"][s]["ci"]
            aucs.append(s_auc)
            err_low.append(s_auc - s_ci[0])
            err_high.append(s_ci[1] - s_auc)
            
        offset = (i - (n_models - 1) / 2) * width
        rects = ax.bar(
            x + offset,
            aucs,
            width,
            yerr=[err_low, err_high],
            capsize=3,
            label=DISPLAY_NAMES[m],
            color=COLORS[m],
            alpha=0.88,
            edgecolor="black",
            linewidth=0.6,
        )
        
    ax.set_ylabel("AUC (Video-Level)")
    ax.set_title("DeepScan In-Domain Evaluation on FaceForensics++ (with 95% Bootstrap CIs)")
    ax.set_xticks(x)
    ax.set_xticklabels(slices, fontweight="bold")
    ax.set_ylim(0.92, 1.005)
    ax.legend(loc="lower left", framealpha=0.9)
    
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_main_benchmark.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "fig_main_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig_main_benchmark (.pdf and .png)")

# ==============================================================================
# Figure 2: Cross-Manipulation Hold-Out Generalization
# ==============================================================================
def plot_holdout_generalization():
    holdouts = summary["holdouts"]
    folds = ["NeuralTextures", "Deepfakes", "FaceSwap", "Face2Face"]
    models = ["legacy_xception", "efficientnet_b4", "Probability Average", "Logistic Regression"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    
    x = np.arange(len(folds))
    width = 0.18
    
    # Left: Held-Out AUC (Unseen)
    for i, m in enumerate(models):
        held_aucs = [holdouts[f][m]["heldout_auc"] for f in folds]
        offset = (i - (len(models) - 1) / 2) * width
        ax1.bar(
            x + offset,
            held_aucs,
            width,
            label=DISPLAY_NAMES[m],
            color=COLORS[m],
            alpha=0.88,
            edgecolor="black",
            linewidth=0.6,
        )
    
    ax1.set_ylabel("AUC (Video-Level)")
    ax1.set_title("Held-Out Manipulation AUC (Unseen Domain)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(folds, fontweight="bold")
    ax1.set_ylim(0.35, 1.02)
    ax1.axhline(0.5, color="gray", linestyle=":", label="Random Chance (0.50)")
    ax1.legend(loc="upper right", framealpha=0.9)
    
    # Right: Seen Methods AUC
    for i, m in enumerate(models):
        seen_aucs = [holdouts[f][m]["seen_auc"] for f in folds]
        offset = (i - (len(models) - 1) / 2) * width
        ax2.bar(
            x + offset,
            seen_aucs,
            width,
            label=DISPLAY_NAMES[m],
            color=COLORS[m],
            alpha=0.88,
            edgecolor="black",
            linewidth=0.6,
        )
        
    ax2.set_title("Seen Manipulation AUC (In-Domain Reference)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(folds, fontweight="bold")
    ax2.set_ylim(0.35, 1.02)
    
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_holdout_generalization.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "fig_holdout_generalization.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig_holdout_generalization (.pdf and .png)")

# ==============================================================================
# Figure 3: Robustness Degradation Curves
# ==============================================================================
def plot_robustness_curves():
    robust_data = summary.get("robustness", {})
    if not robust_data:
        print("[Skip] No robustness data in summary.json")
        return
        
    conditions = [
        "clean", "jpeg_q90", "jpeg_q50", "jpeg_q30",
        "gaussian_blur_sigma1", "gaussian_blur_sigma2",
        "gaussian_noise_std0.02", "gaussian_noise_std0.05", "downscale_x2"
    ]
    cond_labels = [
        "Clean", "JPEG-90", "JPEG-50", "JPEG-30",
        "Blur $\\sigma=1$", "Blur $\\sigma=2$",
        "Noise $\\sigma=0.02$", "Noise $\\sigma=0.05$", "Down 2x"
    ]
    
    models = ["legacy_xception", "efficientnet_b4", "Probability Average", "Logistic Regression"]
    markers = ["o", "s", "^", "D"]
    
    fig, ax = plt.subplots(figsize=(11, 5.5))
    
    x = np.arange(len(conditions))
    for i, m in enumerate(models):
        m_vals = [robust_data[m].get(c, 0.5) for c in conditions]
        ax.plot(
            x,
            m_vals,
            marker=markers[i],
            linewidth=2.2,
            markersize=7,
            label=DISPLAY_NAMES[m],
            color=COLORS[m],
        )
        
    ax.set_ylabel("Video AUC under Perturbation")
    ax.set_xlabel("Perturbation Condition")
    ax.set_title("Model & Ensemble Robustness under Real-World Image Degradations")
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, rotation=20, ha="right", fontweight="bold")
    ax.set_ylim(0.44, 0.55)
    ax.axhline(0.5, color="black", linestyle="--", alpha=0.5, label="Random Chance (0.50)")
    ax.legend(loc="upper right", framealpha=0.9)
    
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_robustness_curves.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "fig_robustness_curves.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig_robustness_curves (.pdf and .png)")


if __name__ == "__main__":
    plot_main_benchmark()
    plot_holdout_generalization()
    plot_robustness_curves()
    print("All publication figures successfully created!")
