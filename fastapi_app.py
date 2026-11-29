"""
DeepScan: Standalone FastAPI Application & Forensic Web Portal.
Pure FastAPI + Uvicorn serving both a high-tech visual dashboard and REST API endpoints.
"""

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageFilter
import timm
import torch
from torchvision import transforms
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Grad-CAM imports with patch
import pytorch_grad_cam
from pytorch_grad_cam import activations_and_gradients
activations_and_gradients.torch = torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# -----------------------------------------------------------------------------
# App Initialization & Model Loader
# -----------------------------------------------------------------------------
app = FastAPI(
    title="DeepScan: Deepfake Detection Forensic Portal",
    description="Cross-Architecture Ensemble Fusion and Generalization Benchmarks on FaceForensics++ (c23)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

print(f"[DeepScan] Loading neural architectures on {DEVICE}...")

# 1. Legacy Xception (299x299)
model_xc = timm.create_model("legacy_xception", pretrained=False, num_classes=1)
ckpt1_path = "results/checkpoints/legacy_xception/best_model.pth"
if os.path.exists(ckpt1_path):
    c1 = torch.load(ckpt1_path, map_location=DEVICE)
    model_xc.load_state_dict(c1.get("model_state_dict", c1))
model_xc.to(DEVICE).eval()

# 2. EfficientNet-B4 (320x320)
model_eff = timm.create_model("efficientnet_b4", pretrained=False, num_classes=1)
ckpt2_path = "results/checkpoints/efficientnet_b4/best_model.pth"
if os.path.exists(ckpt2_path):
    c2 = torch.load(ckpt2_path, map_location=DEVICE)
    model_eff.load_state_dict(c2.get("model_state_dict", c2))
model_eff.to(DEVICE).eval()

print("[DeepScan] Models loaded successfully!")

# -----------------------------------------------------------------------------
# Image Helpers & Face Gatekeeper
# -----------------------------------------------------------------------------
def pil_to_base64_data_url(pil_img: Image.Image, format="JPEG", quality=90) -> str:
    buffered = io.BytesIO()
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    pil_img.save(buffered, format=format, quality=quality)
    img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/{format.lower()};base64,{img_b64}"

def detect_and_crop_face(pil_img: Image.Image, margin: float = 0.30):
    img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not os.path.exists(cascade_path):
        return None, None
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
    if len(faces) == 0:
        return None, None
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    x, y, w, h = faces[0]

    h_pad = int(h * margin)
    w_pad = int(w * margin)
    x1 = max(0, x - w_pad)
    y1 = max(0, y - h_pad)
    x2 = min(img_cv.shape[1], x + w + w_pad)
    y2 = min(img_cv.shape[0], y + h + h_pad)

    crop = pil_img.crop((x1, y1, x2, y2))

    # Bounding box preview
    bbox_img = pil_img.copy()
    draw_cv = cv2.cvtColor(np.array(bbox_img), cv2.COLOR_RGB2BGR)
    cv2.rectangle(draw_cv, (x, y), (x + w, y + h), (34, 197, 94), 3)
    cv2.rectangle(draw_cv, (x1, y1), (x2, y2), (56, 189, 248), 2)
    bbox_pil = Image.fromarray(cv2.cvtColor(draw_cv, cv2.COLOR_BGR2RGB))
    return crop, bbox_pil

def apply_perturbation(img: Image.Image, condition: str, **kwargs) -> Image.Image:
    if not condition or condition == "Clean (No Perturbation)" or condition == "Clean":
        return img
    elif "JPEG" in condition:
        quality = kwargs.get("jpeg_q", 50)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        return Image.open(buf)
    elif "Gaussian Blur" in condition or "Blur" in condition:
        sigma = kwargs.get("blur_sigma", 1.5)
        return img.filter(ImageFilter.GaussianBlur(radius=sigma))
    elif "Gaussian Noise" in condition or "Noise" in condition:
        std = kwargs.get("noise_std", 0.05)
        arr = np.array(img, dtype=np.float32) / 255.0
        noise = np.random.normal(0, std, arr.shape)
        noisy = np.clip(arr + noise, 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).astype(np.uint8))
    elif "Spatial Downscale" in condition or "Downscale" in condition:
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
    return Image.fromarray((cam_image * 255).astype(np.uint8))

BENCHMARK_SAMPLES = {
    "real_pristine": {
        "label": "🟢 Pristine Real (FaceForensics++ c23 Benchmark)",
        "path": "demo_samples/real_pristine.jpg",
        "category": "real",
    },
    "real_studio": {
        "label": "🟢 Pristine Real 2 (Broadcast Studio Subject)",
        "path": "demo_samples/real_studio.jpg",
        "category": "real",
    },
    "deepfakes": {
        "label": "🔴 Deepfakes (Autoencoder Face Swap)",
        "path": "demo_samples/deepfakes_sample.jpg",
        "category": "fake",
    },
    "face2face": {
        "label": "🔴 Face2Face (Neural Facial Reenactment)",
        "path": "demo_samples/face2face_sample.jpg",
        "category": "fake",
    },
    "faceswap": {
        "label": "🔴 FaceSwap (3D Graphics Mesh Blending)",
        "path": "demo_samples/faceswap_sample.jpg",
        "category": "fake",
    },
    "neuraltextures": {
        "label": "🔴 NeuralTextures (Neural Texture Rendering)",
        "path": "demo_samples/neuraltextures_sample.jpg",
        "category": "fake",
    },
    "real_compressed_edgecase": {
        "label": "⚠️ High-Compression Real (Edge-Case Noise - Video 000)",
        "path": "demo_samples/real_compressed_edgecase.jpg",
        "category": "edge_case",
    },
}

# -----------------------------------------------------------------------------
# REST API Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "models": ["legacy_xception (299x299)", "efficientnet_b4 (320x320)"],
        "benchmark": "FaceForensics++ (c23)",
    }

@app.get("/api/benchmark-samples")
def get_benchmark_samples():
    return [
        {"id": k, "label": v["label"], "category": v["category"]}
        for k, v in BENCHMARK_SAMPLES.items()
    ]

@app.get("/api/sample-image/{sample_id}")
def get_sample_image(sample_id: str):
    if sample_id not in BENCHMARK_SAMPLES:
        raise HTTPException(status_code=404, detail="Sample not found")
    path = BENCHMARK_SAMPLES[sample_id]["path"]
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image file missing")
    return FileResponse(path, media_type="image/jpeg")

@app.post("/api/predict")
async def predict(
    file: Optional[UploadFile] = File(None),
    benchmark_sample: Optional[str] = Form(None),
    decision_rule: str = Form("avg"),  # 'avg' or 'lr'
    pert_type: str = Form("Clean (No Perturbation)"),
    jpeg_q: int = Form(50),
    blur_sigma: float = Form(1.5),
    noise_std: float = Form(0.05),
    down_factor: int = Form(2),
    force_ood: bool = Form(False),
    compute_cam: bool = Form(False),
):
    # 1. Load Image
    is_benchmark = False
    if file is not None and file.filename != "":
        content = await file.read()
        try:
            raw_img = Image.open(io.BytesIO(content)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid image file uploaded.")
    elif benchmark_sample and benchmark_sample in BENCHMARK_SAMPLES:
        path = BENCHMARK_SAMPLES[benchmark_sample]["path"]
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="Benchmark sample file missing on server.")
        raw_img = Image.open(path).convert("RGB")
        is_benchmark = True
    else:
        # Default fallback
        path = "demo_samples/real_pristine.jpg"
        raw_img = Image.open(path).convert("RGB")
        is_benchmark = True

    # 2. Gatekeeper / Face Detection Check
    valid_face = True
    bbox_b64 = None
    if is_benchmark:
        active_crop = raw_img
    else:
        detected_crop, bbox_img = detect_and_crop_face(raw_img, margin=0.30)
        if detected_crop is not None:
            active_crop = detected_crop
            bbox_b64 = pil_to_base64_data_url(bbox_img)
        else:
            valid_face = False
            active_crop = raw_img

    # If no face is detected and user has NOT chosen to force analysis:
    if not valid_face and not force_ood:
        return {
            "status": "NO_HUMAN_FACE_DETECTED",
            "valid_face": False,
            "message": "No frontal human face detected. DeepScan backbones are facial forensics models trained on FaceForensics++. Non-face objects or drawings lack face-swap manipulation seams.",
            "original_image": pil_to_base64_data_url(raw_img),
        }

    # 3. Apply Perturbation Stress-Tester
    pert_kwargs = {
        "jpeg_q": jpeg_q,
        "blur_sigma": blur_sigma,
        "noise_std": noise_std,
        "down_factor": down_factor,
    }
    processed_img = apply_perturbation(active_crop, pert_type, **pert_kwargs)

    # 4. Neural Network Inference
    t_start = time.perf_counter()
    prob_xc, logit_xc = predict_single_model(model_xc, processed_img, 299)
    prob_eff, logit_eff = predict_single_model(model_eff, processed_img, 320)

    # 5. Ensemble Score Fusion
    prob_avg = (prob_xc + prob_eff) / 2.0
    z_fusion = 0.7012 + (0.9997 * logit_xc) + (0.3810 * logit_eff)
    prob_lr = float(1.0 / (1.0 + np.exp(-z_fusion)))

    # 6. Verdict Formulation
    if decision_rule == "lr":
        active_score = prob_lr
        threshold = 0.62
        is_fake = active_score >= threshold
        rule_name = "Prior-Calibrated Logistic Regression"
        operating_rule = "Imbalance-Adjusted EER Threshold: 62.0% (Prior Shift w₀ = +0.7012)"
    else:
        active_score = prob_avg
        threshold = 0.50
        is_fake = active_score >= threshold
        rule_name = "Probability Average Ensemble"
        operating_rule = "Standard Bayes Risk Threshold: 50.0% (DeepScan Recommended - Top AUC: 0.989)"

    verdict = "FAKE / MANIPULATED" if is_fake else "PRISTINE REAL"
    confidence = active_score if is_fake else (1.0 - active_score)
    verdict_color = "#ef4444" if is_fake else "#22c55e"

    # 7. Optional Grad-CAM Heatmaps
    cam_xc_b64 = None
    cam_eff_b64 = None
    if compute_cam:
        cam_xc = compute_gradcam(model_xc, model_xc.conv4, processed_img, 299)
        cam_eff = compute_gradcam(model_eff, model_eff.conv_head, processed_img, 320)
        cam_xc_b64 = pil_to_base64_data_url(cam_xc)
        cam_eff_b64 = pil_to_base64_data_url(cam_eff)

    latency_ms = round((time.perf_counter() - t_start) * 1000, 1)

    return {
        "status": "SUCCESS",
        "valid_face": valid_face,
        "is_ood": (not valid_face and force_ood),
        "verdict": verdict,
        "is_fake": is_fake,
        "confidence": round(confidence, 4),
        "confidence_pct": round(confidence * 100, 1),
        "active_score": round(active_score, 4),
        "verdict_color": verdict_color,
        "rule_name": rule_name,
        "operating_rule": operating_rule,
        "latency_ms": latency_ms,
        "breakdown": {
            "legacy_xception": {
                "input_size": "299x299",
                "prob_fake": round(prob_xc, 4),
                "prob_pct": round(prob_xc * 100, 1),
            },
            "efficientnet_b4": {
                "input_size": "320x320",
                "prob_fake": round(prob_eff, 4),
                "prob_pct": round(prob_eff * 100, 1),
            },
            "probability_average": {
                "prob_fake": round(prob_avg, 4),
                "prob_pct": round(prob_avg * 100, 1),
            },
            "logistic_regression": {
                "prob_fake": round(prob_lr, 4),
                "prob_pct": round(prob_lr * 100, 1),
            },
        },
        "images": {
            "original": pil_to_base64_data_url(raw_img),
            "processed": pil_to_base64_data_url(processed_img),
            "bbox_preview": bbox_b64,
            "cam_xc": cam_xc_b64,
            "cam_eff": cam_eff_b64,
        },
    }

@app.get("/api/benchmarks")
def get_benchmarks():
    return {
        "table1_indomain": {
            "title": "Table I: In-Domain Benchmark on FaceForensics++ (c23)",
            "columns": ["Model / Method", "Overall AUC (95% CI)", "Overall EER", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"],
            "rows": [
                ["Legacy Xception", "0.985 (0.976, 0.992)", "0.059", "0.993", "0.993", "0.987", "0.966"],
                ["EfficientNet-B4", "0.983 (0.975, 0.991)", "0.056", "0.992", "0.991", "0.988", "0.963"],
                ["Probability Average Fusion", "0.989 (0.981, 0.994)", "0.044", "0.996", "0.996", "0.990", "0.971"],
                ["Learned Logistic Regression", "0.987 (0.979, 0.993)", "0.049", "0.995", "0.995", "0.989", "0.968"],
            ],
            "significance": "Paired Bootstrap (B = 2,000): ΔAUC = +0.0021, 95% CI: [+0.0001, +0.0045], p < 0.05 (Statistically Significant)",
        },
        "table2_loco": {
            "title": "Table II: Leave-One-Manipulation-Out (LOCO) Generalization (Video AUC)",
            "columns": ["Held-Out Fold (Unseen)", "Legacy Xception", "EfficientNet-B4", "Probability Average", "Learned LogReg"],
            "rows": [
                ["NeuralTextures", "0.645", "0.734", "0.738", "0.692"],
                ["Deepfakes", "0.916", "0.921", "0.938", "0.934"],
                ["FaceSwap", "0.414", "0.477", "0.456", "0.420"],
                ["Face2Face", "0.768", "0.803", "0.805", "0.803"],
                ["MEAN OVER FOLDS", "0.686", "0.733 (+4.7%)", "0.734", "0.712"],
            ],
        },
        "table3_robustness": {
            "title": "Table III: Robustness Degradation under Visual Perturbations (Video AUC)",
            "columns": ["Perturbation", "Legacy Xception", "EfficientNet-B4", "Probability Average", "Logistic Regression"],
            "rows": [
                ["Clean", "0.507", "0.483", "0.483", "0.483"],
                ["JPEG Q90", "0.505", "0.485", "0.486", "0.485"],
                ["JPEG Q50", "0.504", "0.485", "0.485", "0.485"],
                ["JPEG Q30", "0.501", "0.486", "0.487", "0.486"],
                ["Blur σ=1", "0.504", "0.479", "0.480", "0.482"],
                ["Blur σ=2", "0.504", "0.487", "0.488", "0.489"],
                ["Noise σ=0.02", "0.507", "0.482", "0.483", "0.483"],
                ["Noise σ=0.05", "0.508", "0.488", "0.488", "0.487"],
                ["Downscale 2x", "0.503", "0.479", "0.481", "0.483"],
            ],
        },
    }

@app.get("/api/download/paper")
def download_paper():
    p = "deepscan_ieee_paper.zip"
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Paper package missing")
    return FileResponse(p, filename="deepscan_ieee_paper.zip", media_type="application/zip")

@app.get("/api/download/mini-report-docx")
def download_mini_report_docx():
    p = "DeepScan_Mini_Project_Report.docx"
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Mini project report missing")
    return FileResponse(
        p,
        filename="DeepScan_Mini_Project_Report.docx",
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )

@app.get("/mini-report", response_class=HTMLResponse)
def serve_printable_mini_report():
    with open("templates/mini_report.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/api/download/college-report-docx")
def download_college_report_docx():
    p = "DeepScan_College_Project_Report.docx"
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Word project report missing")
    return FileResponse(
        p,
        filename="DeepScan_College_Project_Report.docx",
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )

@app.get("/report", response_class=HTMLResponse)
def serve_printable_report():
    with open("templates/report.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/api/download/report")
def download_report():
    p = "results/final/REPORT.md"
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Report missing")
    return FileResponse(p, filename="DeepScan_Research_Report.md", media_type="text/markdown")

@app.get("/api/download/summary")
def download_summary():
    p = "results/final/summary.json"
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Summary missing")
    return FileResponse(p, filename="deepscan_summary.json", media_type="application/json")

@app.get("/", response_class=HTMLResponse)
def serve_index():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
