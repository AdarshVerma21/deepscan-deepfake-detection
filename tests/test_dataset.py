"""
tests/test_dataset.py

Unit tests for DeepFakeDataset and make_split():
- Generates 20 dummy videos (10 real, 10 fake, 5 frames each) in a temporary directory.
- Runs make_split() with video-level partitioning (70/15/15).
- Asserts:
  (1) No video_id appears in more than one split (zero leakage).
  (2) Image tensor shape is strictly (3, 299, 299).
  (3) Pixel values are normalized to [-1, 1].
"""

import json
import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import unittest

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import make_split, make_official_split, DeepFakeDataset, parse_video_id


class TestDatasetAndSplitting(unittest.TestCase):
    """Test suite for dataset creation, normalization, and video-level splitting."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.real_dir = self.data_dir / "real"
        self.fake_dir = self.data_dir / "fake"
        self.real_dir.mkdir(parents=True, exist_ok=True)
        self.fake_dir.mkdir(parents=True, exist_ok=True)

        self.num_real_videos = 10
        self.num_fake_videos = 10
        self.frames_per_video = 5

        # Generate 10 real videos x 5 frames
        for v in range(self.num_real_videos):
            vid_id = f"real_vid_{v:02d}"
            for f in range(self.frames_per_video):
                filename = f"{vid_id}_{f * 10:04d}.jpg"
                img_array = np.random.randint(0, 256, (120, 120, 3), dtype=np.uint8)
                Image.fromarray(img_array).save(self.real_dir / filename)

        # Generate 10 fake videos x 5 frames
        for v in range(self.num_fake_videos):
            vid_id = f"fake_vid_{v:02d}"
            for f in range(self.frames_per_video):
                filename = f"{vid_id}_{f * 10:04d}.jpg"
                img_array = np.random.randint(0, 256, (120, 120, 3), dtype=np.uint8)
                Image.fromarray(img_array).save(self.fake_dir / filename)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_make_split_and_dataset_integrity(self):
        print("\n" + "=" * 65)
        print(" Running test_make_split_and_dataset_integrity")
        print("=" * 65)
        print(f"Generated dummy dataset in: {self.data_dir}")
        print(f"Total videos: {self.num_real_videos} real + {self.num_fake_videos} fake = 20 videos")
        print(f"Total frames: {20 * self.frames_per_video} frames (5 frames/video)")

        # Run make_split()
        train_ds, val_ds, test_ds = make_split(
            data_dir=self.data_dir,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
            image_size=299,
        )

        train_vids = set(train_ds.get_video_ids())
        val_vids = set(val_ds.get_video_ids())
        test_vids = set(test_ds.get_video_ids())

        print(f"\nVideo distribution across splits:")
        print(f"  Train: {len(train_vids)} unique videos -> {sorted(list(train_vids))}")
        print(f"  Val:   {len(val_vids)} unique videos -> {sorted(list(val_vids))}")
        print(f"  Test:  {len(test_vids)} unique videos -> {sorted(list(test_vids))}")

        # -------------------------------------------------------------
        # Assertion (1): No video_id appears in more than one split
        # -------------------------------------------------------------
        train_val_overlap = train_vids.intersection(val_vids)
        train_test_overlap = train_vids.intersection(test_vids)
        val_test_overlap = val_vids.intersection(test_vids)

        self.assertEqual(
            len(train_val_overlap),
            0,
            f"Frame leakage detected between Train and Val: {train_val_overlap}",
        )
        self.assertEqual(
            len(train_test_overlap),
            0,
            f"Frame leakage detected between Train and Test: {train_test_overlap}",
        )
        self.assertEqual(
            len(val_test_overlap),
            0,
            f"Frame leakage detected between Val and Test: {val_test_overlap}",
        )
        print("\n[OK] Assertion (1) PASSED: Zero video_id overlap across splits (No frame leakage).")

        # Verify all 20 videos are accounted for
        all_partitioned_vids = train_vids.union(val_vids).union(test_vids)
        self.assertEqual(
            len(all_partitioned_vids),
            20,
            f"Expected 20 unique videos, found {len(all_partitioned_vids)}",
        )

        # -------------------------------------------------------------
        # Assertion (2): Image tensor shape is strictly (3, 299, 299)
        # -------------------------------------------------------------
        for split_name, ds in [("Train", train_ds), ("Val", val_ds), ("Test", test_ds)]:
            self.assertGreater(len(ds), 0, f"{split_name} dataset is empty!")
            sample_img, sample_lbl, sample_vid = ds[0]

            self.assertIsInstance(
                sample_img,
                torch.Tensor,
                f"{split_name} sample image is not a torch.Tensor",
            )
            self.assertEqual(
                sample_img.shape,
                (3, 299, 299),
                f"{split_name} tensor shape {sample_img.shape} != (3, 299, 299)",
            )
            self.assertIn(
                sample_lbl,
                (0, 1),
                f"{split_name} sample label {sample_lbl} not in {{0, 1}}",
            )
            self.assertIsInstance(
                sample_vid,
                str,
                f"{split_name} video_id is not a string",
            )
        print("[OK] Assertion (2) PASSED: Image tensor shape is strictly (3, 299, 299).")

        # -------------------------------------------------------------
        # Assertion (3): Pixel values are in [-1, 1]
        # -------------------------------------------------------------
        for split_name, ds in [("Train", train_ds), ("Val", val_ds), ("Test", test_ds)]:
            # Inspect multiple samples to verify normalization
            for idx in range(min(len(ds), 5)):
                img_t, _, _ = ds[idx]
                min_val = img_t.min().item()
                max_val = img_t.max().item()

                # Normalization to [-1, 1] via (x - 0.5) / 0.5 where x in [0, 1]
                self.assertGreaterEqual(
                    min_val,
                    -1.0001,
                    f"{split_name} sample {idx} min value {min_val} < -1.0",
                )
                self.assertLessEqual(
                    max_val,
                    1.0001,
                    f"{split_name} sample {idx} max value {max_val} > 1.0",
                )

        print("[OK] Assertion (3) PASSED: Pixel values are strictly normalized to [-1, 1].")
        print("\nAll assertions verified successfully!")
        print("=" * 65)

    def test_make_official_split(self):
        print("\n" + "=" * 65)
        print(" Running test_make_official_split")
        print("=" * 65)
        splits_dir = self.data_dir / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)

        # Write dummy official splits
        with open(splits_dir / "train.json", "w") as f:
            json.dump([["100", "200"], ["300", "400"]], f)
        with open(splits_dir / "val.json", "w") as f:
            json.dump([["500", "600"]], f)
        with open(splits_dir / "test.json", "w") as f:
            json.dump([["700", "800"]], f)

        # Create dummy crops following official FF++ naming format
        # Real crops: real_<video>_<frame:05d>.jpg
        dummy_img = Image.fromarray(np.random.randint(0, 256, (120, 120, 3), dtype=np.uint8))
        dummy_img.save(self.real_dir / "real_100_00010.jpg")
        dummy_img.save(self.real_dir / "real_500_00010.jpg")
        dummy_img.save(self.real_dir / "real_700_00010.jpg")

        # Fake crops: <method>_<id1>_<id2>_<frame:05d>.jpg
        dummy_img.save(self.fake_dir / "Deepfakes_100_200_00010.jpg")
        dummy_img.save(self.fake_dir / "Face2Face_500_600_00010.jpg")
        dummy_img.save(self.fake_dir / "NeuralTextures_800_700_00010.jpg")

        train_ds, val_ds, test_ds = make_official_split(
            data_dir=self.data_dir,
            splits_dir=splits_dir,
            image_size=299,
        )

        train_vids = set(train_ds.get_video_ids())
        val_vids = set(val_ds.get_video_ids())
        test_vids = set(test_ds.get_video_ids())

        print("Official split distribution:")
        print("  Train vids:", sorted(list(train_vids)))
        print("  Val vids:  ", sorted(list(val_vids)))
        print("  Test vids: ", sorted(list(test_vids)))

        # Assert correct video_id format (method + video name)
        self.assertIn("real_100", train_vids)
        self.assertIn("Deepfakes_100_200", train_vids)
        self.assertIn("real_500", val_vids)
        self.assertIn("Face2Face_500_600", val_vids)
        self.assertIn("real_700", test_vids)
        self.assertIn("NeuralTextures_800_700", test_vids)

        # Assert zero split leakage
        self.assertEqual(len(train_vids.intersection(val_vids)), 0)
        self.assertEqual(len(train_vids.intersection(test_vids)), 0)
        self.assertEqual(len(val_vids.intersection(test_vids)), 0)
        print("[OK] Official split mapping and zero-leakage verified successfully.")


if __name__ == "__main__":
    unittest.main()
