"""
Unit tests for scripts/robustness.py, scripts/gradcam.py, and scripts/run_fusion_robust.py
Runs completely locally on dummy test data without touching any remote resources.
"""

import os
import sys
import shutil
import tempfile
import json
import csv
from pathlib import Path
from PIL import Image
import torch
import numpy as np

# Ensure root on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import timm
from scripts.robustness import (
    apply_jpeg,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_downscale,
    PERTURBATION_CONDITIONS,
)
from scripts.gradcam import (
    get_target_layers,
    pick_test_crops,
)
from scripts.run_fusion_robust import (
    load_score_csv,
    align_val_scores,
    align_test_scores_for_condition,
)


def create_dummy_ffpp_dataset(base_dir: Path):
    """Creates a miniature FF++ directory with real and 4 fake manipulation methods."""
    methods = ["real", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    faces_dir = base_dir / "data" / "ffpp_faces"
    splits_dir = base_dir / "data" / "splits"
    faces_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    (faces_dir / "real").mkdir(parents=True, exist_ok=True)
    (faces_dir / "fake").mkdir(parents=True, exist_ok=True)

    # Pairs:
    # 001, 002 for train
    # 003, 004 for val
    # 005, 006 for test
    train_pairs = [["001", "002"]]
    val_pairs = [["003", "004"]]
    test_pairs = [["005", "006"]]

    for name, pairs in [("train.json", train_pairs), ("val.json", val_pairs), ("test.json", test_pairs)]:
        with open(splits_dir / name, "w") as f:
            json.dump(pairs, f)

    # Generate dummy crops
    for id1, id2 in [("005", "006")]:
        # Real crops for 005 and 006
        for vid in [id1, id2]:
            for frame_idx in range(5):
                img = Image.fromarray(np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8))
                img_path = faces_dir / "real" / f"real_{vid}_{frame_idx:05d}.jpg"
                img.save(img_path)

        # Fake crops for each method
        for m in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
            for v_pair in [f"{id1}_{id2}", f"{id2}_{id1}"]:
                for frame_idx in range(5):
                    img = Image.fromarray(np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8))
                    img_path = faces_dir / "fake" / f"{m}_{v_pair}_{frame_idx:05d}.jpg"
                    img.save(img_path)

    return faces_dir, splits_dir


def test_perturbation_functions():
    img = Image.new("RGB", (64, 64), color=(128, 128, 128))
    # Test JPEG
    for q in [90, 50, 30]:
        pj = apply_jpeg(img, q)
        assert pj.size == (64, 64)

    # Test Blur
    for s in [1.0, 2.0]:
        pb = apply_gaussian_blur(img, s)
        assert pb.size == (64, 64)

    # Test Noise
    for std in [0.02, 0.05]:
        pn = apply_gaussian_noise(img, std, seed=42)
        assert pn.size == (64, 64)

    # Test Downscale
    pd = apply_downscale(img, 2)
    assert pd.size == (64, 64)

    print("test_perturbation_functions passed!")


def test_gradcam_target_layers():
    m1 = timm.create_model("legacy_xception", pretrained=False, num_classes=1)
    t1 = get_target_layers(m1, "legacy_xception")
    assert len(t1) == 1 and t1[0] == m1.conv4

    m2 = timm.create_model("efficientnet_b4", pretrained=False, num_classes=1)
    t2 = get_target_layers(m2, "efficientnet_b4")
    assert len(t2) == 1 and t2[0] == m2.conv_head

    m3 = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
    t3 = get_target_layers(m3, "convnext_tiny")
    assert len(t3) == 1 and t3[0] == m3.stages[-1].blocks[-1].conv_dw

    print("test_gradcam_target_layers passed!")


def test_robustness_and_fusion_pipeline():
    tmp_dir = Path(tempfile.mkdtemp())
    try:
        faces_dir, splits_dir = create_dummy_ffpp_dataset(tmp_dir)

        # Create dummy checkpoint for convnext_tiny
        ckpt_dir = tmp_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        m = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
        ckpt_path = ckpt_dir / "best_model.pth"
        torch.save({
            "model": "convnext_tiny",
            "state_dict": m.state_dict(),
            "epoch": 1,
        }, ckpt_path)

        # 1. Run robustness.py via python script execution
        res_dir = tmp_dir / "results"
        rob_scores_dir = res_dir / "robust_scores"
        rob_json = res_dir / "robustness_convnext_tiny.json"

        cmd_rob = (
            f"{sys.executable} scripts/robustness.py "
            f"--model convnext_tiny "
            f"--checkpoint {ckpt_path} "
            f"--ffpp-dir {faces_dir} "
            f"--splits-dir {splits_dir} "
            f"--output-json {rob_json} "
            f"--save-scores-dir {rob_scores_dir} "
            f"--batch-size 8 "
        )
        ret = os.system(cmd_rob)
        assert ret == 0, f"robustness.py failed with return code {ret}"
        assert rob_json.is_file(), "robustness JSON not created!"

        with open(rob_json) as f:
            rob_data = json.load(f)
        assert rob_data["model"] == "convnext_tiny"
        for cond in PERTURBATION_CONDITIONS:
            assert cond in rob_data["conditions"]
            csv_path = rob_scores_dir / f"convnext_tiny_{cond}.csv"
            assert csv_path.is_file(), f"Missing CSV for {cond}"

        print("test robustness.py execution passed!")

        # 2. Run gradcam.py
        cmd_cam = (
            f"{sys.executable} scripts/gradcam.py "
            f"--model convnext_tiny "
            f"--checkpoint {ckpt_path} "
            f"--ffpp-dir {faces_dir} "
            f"--splits-dir {splits_dir} "
            f"--output-dir {res_dir} "
            f"--num-samples-per-class 1 "
            f"--device cpu "
        )
        ret_cam = os.system(cmd_cam)
        assert ret_cam == 0, f"gradcam.py failed with return code {ret_cam}"
        assert (res_dir / "gradcam_convnext_tiny.png").is_file(), "GradCAM PNG not created!"
        assert (res_dir / "gradcam_convnext_tiny.pdf").is_file(), "GradCAM PDF not created!"
        print("test gradcam.py execution passed!")

        # 3. Create clean scores for two models to test run_fusion_robust.py
        # Model A: convnext_tiny
        # Model B: efficientnet_b4 (simulated scores)
        clean_scores_dir = res_dir / "clean_scores"
        clean_scores_dir.mkdir(parents=True, exist_ok=True)

        for m_name in ["convnext_tiny", "efficientnet_b4"]:
            # Clean scores with val and test
            clean_csv = clean_scores_dir / f"scores_{m_name}.csv"
            with open(clean_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["split", "video_id", "method", "label", "score"])
                # Add VAL rows (for fitting fusion)
                writer.writerow(["val", "real_003", "real", "0", "0.2"])
                writer.writerow(["val", "real_004", "real", "0", "0.3"])
                writer.writerow(["val", "Deepfakes_003_004", "Deepfakes", "1", "0.8"])
                writer.writerow(["val", "Face2Face_003_004", "Face2Face", "1", "0.9"])
                # Add TEST rows
                writer.writerow(["test", "real_005", "real", "0", "0.25"])
                writer.writerow(["test", "real_006", "real", "0", "0.35"])
                writer.writerow(["test", "Deepfakes_005_006", "Deepfakes", "1", "0.75"])
                writer.writerow(["test", "Face2Face_005_006", "Face2Face", "1", "0.85"])

            # Also create condition CSVs in rob_scores_dir for efficientnet_b4
            for cond in PERTURBATION_CONDITIONS:
                c_path = rob_scores_dir / f"{m_name}_{cond}.csv"
                if not c_path.is_file():
                    with open(c_path, "w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(["split", "video_id", "method", "label", "score"])
                        writer.writerow(["test", "real_005", "real", "0", "0.3"])
                        writer.writerow(["test", "real_006", "real", "0", "0.4"])
                        writer.writerow(["test", "Deepfakes_005_006", "Deepfakes", "1", "0.7"])
                        writer.writerow(["test", "Face2Face_005_006", "Face2Face", "1", "0.8"])

        fusion_json = res_dir / "robustness_fusion.json"
        cmd_fus = (
            f"{sys.executable} scripts/run_fusion_robust.py "
            f"--models convnext_tiny efficientnet_b4 "
            f"--clean-scores-dir {clean_scores_dir} "
            f"--robust-scores-dir {rob_scores_dir} "
            f"--output-json {fusion_json} "
        )
        ret_fus = os.system(cmd_fus)
        assert ret_fus == 0, f"run_fusion_robust.py failed with return code {ret_fus}"
        assert fusion_json.is_file(), "robustness_fusion.json not created!"

        with open(fusion_json) as f:
            f_data = json.load(f)
        assert "auc_matrix" in f_data
        assert "average_fusion" in f_data["auc_matrix"]
        assert "learned_fusion" in f_data["auc_matrix"]
        print("test run_fusion_robust.py execution passed!")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_perturbation_functions()
    test_gradcam_target_layers()
    test_robustness_and_fusion_pipeline()
    print("\nALL LOCAL TESTS PASSED SUCCESSFULLY!")
