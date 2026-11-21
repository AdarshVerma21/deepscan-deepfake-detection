"""
tests/test_holdout_scores.py

Validity check for scripts/eval_cross.py with --hold-out-method X and --save-scores.
Asserts that:
1. VAL rows do NOT contain fake videos of method X (the held-out method).
2. TEST rows contain real videos and ALL four manipulation methods (Deepfakes, Face2Face, FaceSwap, NeuralTextures).
"""

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


def setup_smoke_dataset(smoke_dir: Path):
    """Creates a minimal smoke dataset matching official splits for val and test."""
    smoke_dir.mkdir(parents=True, exist_ok=True)
    real_dir = smoke_dir / "real"
    fake_dir = smoke_dir / "fake"
    real_dir.mkdir(exist_ok=True)
    fake_dir.mkdir(exist_ok=True)

    # Helper to save a dummy 299x299 RGB image
    dummy_img = Image.new("RGB", (299, 299), color=(128, 128, 128))

    # Val pair from data/splits/val.json: ["720", "672"]
    # Test pair from data/splits/test.json: ["953", "974"]
    methods = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]

    # Real videos
    dummy_img.save(real_dir / "real_720_00000.jpg")  # in val
    dummy_img.save(real_dir / "real_953_00000.jpg")  # in test

    # Fake videos for val
    for m in methods:
        dummy_img.save(fake_dir / f"{m}_720_672_00000.jpg")

    # Fake videos for test
    for m in methods:
        dummy_img.save(fake_dir / f"{m}_953_974_00000.jpg")


def run_validity_check():
    temp_dir = REPO_ROOT / "data" / "temp_holdout_smoke"
    scores_csv = REPO_ROOT / "results" / "temp_holdout_scores.csv"
    output_json = REPO_ROOT / "results" / "temp_holdout_eval.json"
    ckpt_path = REPO_ROOT / "results" / "smoke_best_model.pth"

    try:
        setup_smoke_dataset(temp_dir)

        hold_out = "Deepfakes"
        all_methods = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]

        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_cross.py"),
            "--checkpoint", str(ckpt_path),
            "--ffpp-dir", str(temp_dir),
            "--splits-dir", str(REPO_ROOT / "data" / "splits"),
            "--hold-out-method", hold_out,
            "--save-scores", str(scores_csv),
            "--output-json", str(output_json),
            "--batch-size", "4",
        ]

        print(f"Running command: {' '.join(cmd)}\n")
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            print("STDOUT:", proc.stdout)
            print("STDERR:", proc.stderr)
            raise RuntimeError(f"eval_cross.py failed with return code {proc.returncode}")

        print("--- eval_cross.py STDOUT Summary ---")
        for line in proc.stdout.splitlines():
            if "Evaluating" in line or "Scores" in line or "Notice" in line:
                print(" ", line)
        print("------------------------------------\n")

        # Parse generated CSV
        assert scores_csv.exists(), f"Score CSV {scores_csv} was not created!"
        val_methods = set()
        test_methods = set()
        val_rows = []
        test_rows = []

        with open(scores_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                split = row["split"]
                m = row["method"]
                lbl = int(row["label"])
                vid = row["video_id"]
                if split == "val":
                    val_methods.add(m)
                    val_rows.append((vid, m, lbl))
                elif split == "test":
                    test_methods.add(m)
                    test_rows.append((vid, m, lbl))

        print(f"VAL Rows Count: {len(val_rows)}")
        for vid, m, lbl in val_rows:
            print(f"  val: video={vid:<25} method={m:<15} label={lbl}")

        print(f"\nTEST Rows Count: {len(test_rows)}")
        for vid, m, lbl in test_rows:
            print(f"  test: video={vid:<25} method={m:<15} label={lbl}")

        # 1. VAL check: must NOT contain fake videos of method X
        val_fake_methods = {m for vid, m, lbl in val_rows if lbl == 1}
        print(f"\nAsserting VAL fake methods: {val_fake_methods}")
        assert hold_out not in val_fake_methods, (
            f"FAILED: Held-out method '{hold_out}' was found in VAL split fake rows! {val_fake_methods}"
        )
        assert "real" in val_methods, "FAILED: Real videos missing from VAL split!"
        for other in ["Face2Face", "FaceSwap", "NeuralTextures"]:
            assert other in val_fake_methods, f"FAILED: Non-held-out method '{other}' missing from VAL!"
        print(f" PASSED: VAL does NOT contain '{hold_out}' fakes, and contains real + other manipulation methods.")

        # 2. TEST check: must contain real videos and ALL four methods
        print(f"\nAsserting TEST methods: {test_methods}")
        assert "real" in test_methods, "FAILED: Real videos missing from TEST split!"
        for m in all_methods:
            assert m in test_methods, f"FAILED: Method '{m}' missing from TEST split!"
        print(f" PASSED: TEST contains real videos and all four manipulation methods ({all_methods}).")

        print("\nALL VALIDITY ASSERTIONS PASSED SUCCESSFULLY!")

    finally:
        # Cleanup
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        if scores_csv.exists():
            scores_csv.unlink()
        if output_json.exists():
            output_json.unlink()


if __name__ == "__main__":
    run_validity_check()
