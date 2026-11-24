"""
DeepScan: Interactive Deepfake Detection & Research Demo Web Application
Built with Streamlit and PyTorch.
"""

import io
import json
import os
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter
import streamlit as st
import timm
import torch
from torchvision import transforms

# GradCAM imports with compatibility patch
import pytorch_grad_cam
from pytorch_grad_cam import activations_and_gradients
activations_and_gradients.torch = torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# -----------------------------------------------------------------------------
# App Configuration & Page Layout
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DeepScan: Deepfake Detection Research Portal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-Tech Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    .metric-val {
        font-size: 1.9rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-supported {
        background-color: #065f46;
        color: #34d399;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-ieee {
        background: linear-gradient(135deg, #0284c7, #2563eb);
        color: white;
        padding: 4px 12px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 8px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Cached Model Loader
# -----------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource(show_spinner="Loading DeepScan neural architectures...")
def load_models():
    # 1. Legacy Xception (299x299)
    m1 = timm.create_model("legacy_xception", pretrained=False, num_classes=1)
    ckpt1_path = "results/checkpoints/legacy_xception/best_model.pth"
    if os.path.exists(ckpt1_path):
        ckpt1 = torch.load(ckpt1_path, map_location=DEVICE)
        m1.load_state_dict(ckpt1.get("model_state_dict", ckpt1))
    m1.to(DEVICE).eval()

    # 2. EfficientNet-B4 (380x380)
    m2 = timm.create_model("efficientnet_b4", pretrained=False, num_classes=1)
    ckpt2_path = "results/checkpoints/efficientnet_b4/best_model.pth"
    if os.path.exists(ckpt2_path):
        ckpt2 = torch.load(ckpt2_path, map_location=DEVICE)
        m2.load_state_dict(ckpt2.get("model_state_dict", ckpt2))
    m2.to(DEVICE).eval()

    return m1, m2

model_xc, model_eff = load_models()

# -----------------------------------------------------------------------------
# Image Preprocessing & Perturbation Helpers
# -----------------------------------------------------------------------------
def apply_perturbation(img: Image.Image, condition: str, **kwargs) -> Image.Image:
    """Applies realistic image degradation matching DeepScan benchmark protocol."""
    if condition == "Clean (No Perturbation)":
        return img
    elif "JPEG" in condition:
        quality = kwargs.get("jpeg_q", 50)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        return Image.open(buf)
    elif "Gaussian Blur" in condition:
        sigma = kwargs.get("blur_sigma", 1.5)
        return img.filter(ImageFilter.GaussianBlur(radius=sigma))
    elif "Gaussian Noise" in condition:
        std = kwargs.get("noise_std", 0.05)
        arr = np.array(img, dtype=np.float32) / 255.0
        noise = np.random.normal(0, std, arr.shape)
        noisy = np.clip(arr + noise, 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).astype(np.uint8))
    elif "Spatial Downscale" in condition:
        factor = kwargs.get("down_factor", 2)
        w, h = img.size
        small = img.resize((max(16, w // factor), max(16, h // factor)), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    return img

def predict_single_model(model, img: Image.Image, input_size: int):
    preprocess = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    tensor = preprocess(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor).squeeze()
        prob = torch.sigmoid(logits).item()
    return prob, logits.item()

def compute_gradcam(model, target_layer, img: Image.Image, input_size: int):
    img_resized = img.resize((input_size, input_size))
    rgb_norm = np.float32(img_resized) / 255.0
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    tensor = preprocess(img_resized).unsqueeze(0).to(DEVICE)
    cam = GradCAM(model=model, target_layers=[target_layer])
    targets = [ClassifierOutputTarget(0)]
    grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]
    cam_image = show_cam_on_image(rgb_norm, grayscale_cam, use_rgb=True)
    return cam_image

# -----------------------------------------------------------------------------
# Top Navigation Bar & Hero Section
# -----------------------------------------------------------------------------
st.markdown('<div class="badge-ieee">IEEE CONFERENCE RESEARCH DEMO</div>', unsafe_allow_html=True)
st.markdown('<div class="main-header">DeepScan: Multi-Model Deepfake Detection & Generalization</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Interactive Forensic Playground, Generalization Benchmarks, and Grad-CAM Explainability on FaceForensics++</div>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Live Scanner & Stress-Tester",
    "📊 Research Benchmarks & Empirical Proofs",
    "📈 Publication Figures & Explainability",
    "📑 IEEE Paper & Documentation",
])

# =============================================================================
# TAB 1: Live Scanner & Stress-Tester
# =============================================================================
with tab1:
    st.markdown("### Interactive Forensic Scanner & Real-Time Perturbation Playground")
    st.markdown("Upload any face crop or pick from verified benchmark samples to run real-time inference through **Dual Convolutional Backbones** and **Calibrated Score Fusion**.")

    col_input, col_results = st.columns([1, 1.25], gap="large")

    with col_input:
        st.markdown("#### 1. Select Input Face")
        input_mode = st.radio(
            "Input Mode:",
            ["Choose Benchmark Sample (FF++)", "Upload Custom Image"],
            horizontal=True
        )

        sample_options = {
            "🟢 Pristine Real (FaceForensics++)": "demo_samples/real_pristine.jpg",
            "🔴 Deepfakes (Autoencoder Swap)": "demo_samples/deepfakes_sample.jpg",
            "🔴 Face2Face (Neural Reenactment)": "demo_samples/face2face_sample.jpg",
            "🔴 FaceSwap (3D Mesh Blending)": "demo_samples/faceswap_sample.jpg",
            "🔴 NeuralTextures (Neural Rendering)": "demo_samples/neuraltextures_sample.jpg",
        }

        if input_mode == "Choose Benchmark Sample (FF++)":
            selected_sample_label = st.selectbox("Select Test Sample:", list(sample_options.keys()))
            sample_path = sample_options[selected_sample_label]
            if os.path.exists(sample_path):
                raw_image = Image.open(sample_path).convert("RGB")
            else:
                st.error("Sample image missing. Please upload an image.")
                raw_image = Image.new("RGB", (299, 299), color=(128, 128, 128))
        else:
            uploaded_file = st.file_uploader("Upload Face Image (.jpg, .jpeg, .png):", type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                raw_image = Image.open(uploaded_file).convert("RGB")
            else:
                # Fallback to pristine
                sample_path = "demo_samples/real_pristine.jpg"
                raw_image = Image.open(sample_path).convert("RGB") if os.path.exists(sample_path) else Image.new("RGB", (299, 299))

        # Perturbation Playground
        with st.expander("⚡ Real-Time Robustness Stress-Tester (Perturbations)", expanded=False):
            st.markdown("Simulate real-world transmission compression, blur, or sensor noise:")
            pert_type = st.selectbox(
                "Perturbation Type:",
                ["Clean (No Perturbation)", "JPEG Compression", "Gaussian Blur", "Gaussian Noise", "Spatial Downscale"]
            )
            kwargs = {}
            if pert_type == "JPEG Compression":
                kwargs["jpeg_q"] = st.slider("JPEG Quality Factor (Lower = More Compressed):", 10, 95, 50, step=5)
            elif pert_type == "Gaussian Blur":
                kwargs["blur_sigma"] = st.slider("Blur Radius / Sigma:", 0.5, 3.0, 1.5, step=0.25)
            elif pert_type == "Gaussian Noise":
                kwargs["noise_std"] = st.slider("Noise Std Deviation:", 0.01, 0.10, 0.05, step=0.01)
            elif pert_type == "Spatial Downscale":
                kwargs["down_factor"] = st.select_slider("Downscaling Factor:", options=[2, 4, 8], value=2)

        processed_image = apply_perturbation(raw_image, pert_type, **kwargs)

        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.image(raw_image, caption="Original Input Face", use_container_width=True)
        with col_img2:
            st.image(processed_image, caption=f"Active Input: {pert_type}", use_container_width=True)

    with col_results:
        st.markdown("#### 2. Multi-Model Inference & Fusion Engine")

        # Run inference
        prob_xc, logit_xc = predict_single_model(model_xc, processed_image, 299)
        prob_eff, logit_eff = predict_single_model(model_eff, processed_image, 380)

        # Fusion Formulas
        prob_avg = (prob_xc + prob_eff) / 2.0
        # Learned Logistic Regression weights from DeepScan validation calibration:
        # z = 0.7012 + 0.9997 * z_xc + 0.3810 * z_eff
        z_fusion = 0.7012 + (0.9997 * logit_xc) + (0.3810 * logit_eff)
        prob_lr = 1.0 / (1.0 + np.exp(-z_fusion))

        # Main Verdict Card
        verdict_is_fake = prob_lr >= 0.50
        verdict_text = "FAKE / MANIPULATED" if verdict_is_fake else "PRISTINE REAL"
        verdict_color = "#ef4444" if verdict_is_fake else "#22c55e"
        confidence = prob_lr if verdict_is_fake else (1.0 - prob_lr)

        st.markdown(f"""
        <div style="background-color: #1e293b; border-left: 6px solid {verdict_color}; border-radius: 8px; padding: 18px; margin-bottom: 20px;">
            <div style="font-size: 0.85rem; color: #94a3b8; font-weight: 600; text-transform: uppercase;">Learned Ensemble Fusion Verdict</div>
            <div style="font-size: 2.1rem; font-weight: 800; color: {verdict_color};">{verdict_text}</div>
            <div style="font-size: 1.05rem; color: #f8fafc; margin-top: 4px;">
                Confidence: <strong>{confidence*100:.1f}%</strong> | Fake Probability: <strong>{prob_lr:.4f}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Model Scores Breakdown Table
        st.markdown("##### Model & Ensemble Probability Breakdown")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("Legacy Xception (299×299)", f"{prob_xc*100:.1f}% Fake")
            st.progress(prob_xc)
            st.metric("Probability Average Fusion", f"{prob_avg*100:.1f}% Fake")
            st.progress(prob_avg)
        with col_m2:
            st.metric("EfficientNet-B4 (380×380)", f"{prob_eff*100:.1f}% Fake")
            st.progress(prob_eff)
            st.metric("Learned Logistic Regression", f"{prob_lr*100:.1f}% Fake")
            st.progress(prob_lr)

        # Grad-CAM Toggle
        st.markdown("---")
        show_gradcam = st.checkbox("🔍 Compute Real-Time Grad-CAM Visual Heatmaps", value=False)
        if show_gradcam:
            with st.spinner("Generating Grad-CAM activation maps across backbones..."):
                cam_xc = compute_gradcam(model_xc, model_xc.conv4, processed_image, 299)
                cam_eff = compute_gradcam(model_eff, model_eff.conv_head, processed_image, 380)

                col_cam1, col_cam2 = st.columns(2)
                with col_cam1:
                    st.image(cam_xc, caption="Legacy Xception Grad-CAM (Boundary & High-Freq Seams)", use_container_width=True)
                with col_cam2:
                    st.image(cam_eff, caption="EfficientNet-B4 Grad-CAM (Facial Landmarks & Texture)", use_container_width=True)


# =============================================================================
# TAB 2: Research Benchmarks & Empirical Proofs
# =============================================================================
with tab2:
    st.markdown("### DeepScan Empirical Benchmarks on FaceForensics++ (c23)")
    st.markdown("All reported values are evaluated on the official test split ($N = 698$ videos) with **2,000 paired-bootstrap iterations** to calculate 95% empirical confidence intervals.")

    # 4 Metric Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">In-Domain Top AUC</div>
            <div class="metric-val" style="color: #38bdf8;">0.989</div>
            <div style="font-size: 0.8rem; color: #94a3b8;">Average Fusion (95% CI: 0.981-0.994)</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Bootstrap Hypothesis Test</div>
            <div class="metric-val" style="color: #34d399;">+0.0021</div>
            <div><span class="badge-supported">p &lt; 0.05 SUPPORTED</span></div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Generalization Transfer</div>
            <div class="metric-val" style="color: #fbbf24;">+4.7%</div>
            <div style="font-size: 0.8rem; color: #94a3b8;">EfficientNet over Xception on Held-Out</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Lowest Equal Error Rate</div>
            <div class="metric-val" style="color: #a78bfa;">0.044</div>
            <div style="font-size: 0.8rem; color: #94a3b8;">Overall EER (Probability Average)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Table 1: In-domain
    st.markdown("#### Table I: Main In-Domain Benchmark (Video-Level Metrics with 95% Bootstrap CIs)")
    table1_data = {
        "Model / Method": ["Legacy Xception", "EfficientNet-B4", "Probability Average Fusion", "Learned Logistic Regression"],
        "Overall AUC (95% CI)": ["0.985 (0.976, 0.992)", "0.983 (0.975, 0.991)", "0.989 (0.981, 0.994)", "0.987 (0.979, 0.993)"],
        "Overall EER (95% CI)": ["0.059 (0.034, 0.079)", "0.056 (0.036, 0.077)", "0.044 (0.028, 0.063)", "0.049 (0.029, 0.072)"],
        "Deepfakes AUC": ["0.993", "0.992", "0.996", "0.995"],
        "Face2Face AUC": ["0.993", "0.991", "0.996", "0.995"],
        "FaceSwap AUC": ["0.987", "0.988", "0.990", "0.989"],
        "NeuralTextures AUC": ["0.966", "0.963", "0.971", "0.968"],
    }
    st.dataframe(table1_data, use_container_width=True)

    # Paired Bootstrap Callout
    st.info("""
    🔬 **Statistical Significance Finding:** Comparing Learned Logistic Regression Fusion vs. the best single model (Legacy Xception) via paired bootstrapping ($B = 2,000$ resamples) yields:
    - **Mean AUC Difference ($\Delta\text{AUC}$):** $+0.0021$
    - **95% Empirical Confidence Interval:** $[+0.0001, +0.0045]$
    - **Fraction where Fusion beats Single Model:** $98.35\%$ ($p < 0.05$)
    Because the 95% confidence interval strictly excludes zero, the superiority of multi-model score fusion is statistically confirmed.
    """)

    # Table 2: LOCO Generalization
    st.markdown("#### Table II: Leave-One-Manipulation-Out (LOCO) Generalization (Video AUC)")
    table2_data = {
        "Held-Out Fold (Unseen Method)": ["NeuralTextures", "Deepfakes", "FaceSwap", "Face2Face", "MEAN OVER FOLDS"],
        "Legacy Xception": ["0.645", "0.916", "0.414", "0.768", "0.686"],
        "EfficientNet-B4": ["0.734", "0.921", "0.477", "0.803", "0.733 (+4.7%)"],
        "Probability Average Fusion": ["0.738", "0.938", "0.456", "0.805", "0.734"],
        "Learned Logistic Regression": ["0.692", "0.934", "0.420", "0.803", "0.712"],
    }
    st.dataframe(table2_data, use_container_width=True)

    # Table 3: Robustness Matrix
    st.markdown("#### Table III: Robustness Degradation under Visual Perturbations (Video AUC)")
    table3_data = {
        "Model / Method": ["Legacy Xception", "EfficientNet-B4", "Probability Average", "Logistic Regression"],
        "Clean": ["0.507", "0.483", "0.483", "0.483"],
        "JPEG Q90": ["0.505", "0.485", "0.486", "0.485"],
        "JPEG Q50": ["0.504", "0.485", "0.485", "0.485"],
        "JPEG Q30": ["0.501", "0.486", "0.487", "0.486"],
        "Blur σ=1": ["0.504", "0.479", "0.480", "0.482"],
        "Blur σ=2": ["0.504", "0.487", "0.488", "0.489"],
        "Noise σ=0.02": ["0.507", "0.482", "0.483", "0.483"],
        "Noise σ=0.05": ["0.508", "0.488", "0.488", "0.487"],
        "Downscale 2x": ["0.503", "0.479", "0.481", "0.483"],
    }
    st.dataframe(table3_data, use_container_width=True)


# =============================================================================
# TAB 3: Publication Figures & Explainability
# =============================================================================
with tab3:
    st.markdown("### High-Resolution Publication Figures (300 DPI Vector)")
    st.markdown("These figures are embedded directly into the submitted IEEE conference paper.")

    fig_tab1, fig_tab2, fig_tab3 = st.tabs([
        "Figure 1: In-Domain Benchmark & CIs",
        "Figure 2: Cross-Manipulation Transfer Gap",
        "Figure 3: Robustness Degradation Curves",
    ])

    with fig_tab1:
        if os.path.exists("results/final/fig_main_benchmark.png"):
            st.image("results/final/fig_main_benchmark.png", caption="Figure 1: DeepScan In-Domain Benchmark on FaceForensics++ with 95% Bootstrap Confidence Intervals.", use_container_width=True)
        else:
            st.warning("Figure 1 not found.")

    with fig_tab2:
        if os.path.exists("results/final/fig_holdout_generalization.png"):
            st.image("results/final/fig_holdout_generalization.png", caption="Figure 2: Leave-One-Manipulation-Out (LOCO) Generalization: Held-Out AUC vs Seen AUC.", use_container_width=True)
        else:
            st.warning("Figure 2 not found.")

    with fig_tab3:
        if os.path.exists("results/final/fig_robustness_curves.png"):
            st.image("results/final/fig_robustness_curves.png", caption="Figure 3: Model & Ensemble Degradation Curves across 9 Real-World Visual Perturbations.", use_container_width=True)
        else:
            st.warning("Figure 3 not found.")


# =============================================================================
# TAB 4: IEEE Paper & Documentation
# =============================================================================
with tab4:
    st.markdown("### IEEE Conference Paper & Research Artifacts")
    st.markdown("Download the complete ready-to-compile LaTeX package, research report, and citation.")

    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        if os.path.exists("deepscan_ieee_paper.zip"):
            with open("deepscan_ieee_paper.zip", "rb") as f:
                st.download_button(
                    "📦 Download IEEE LaTeX Package (.zip)",
                    data=f,
                    file_name="deepscan_ieee_paper.zip",
                    mime="application/zip",
                    use_container_width=True,
                )
    with col_d2:
        if os.path.exists("results/final/REPORT.md"):
            with open("results/final/REPORT.md", "r", encoding="utf-8") as f:
                st.download_button(
                    "📄 Download Research Report (.md)",
                    data=f.read(),
                    file_name="DeepScan_Research_Report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
    with col_d3:
        if os.path.exists("results/final/summary.json"):
            with open("results/final/summary.json", "r", encoding="utf-8") as f:
                st.download_button(
                    "📊 Download Summary Data (.json)",
                    data=f.read(),
                    file_name="deepscan_summary.json",
                    mime="application/json",
                    use_container_width=True,
                )

    st.markdown("#### BibTeX Citation")
    st.code("""@inproceedings{verma2026deepscan,
  title={DeepScan: Cross-Architecture Ensemble Fusion and Generalization Benchmarks for Deepfake Detection},
  author={Verma, Adarsh},
  booktitle={IEEE Conference Proceedings},
  year={2026}
}""", language="bibtex")

    st.markdown("---")
    st.caption("DeepScan Framework © 2026 Adarsh Verma. Built for rigorous computer vision and forensic biometrics research.")
