#!/usr/bin/env python3
"""
scripts/extract_faces.py

Extracts face crops from FaceForensics++ (FF++) videos using MediaPipe.
- Samples every N-th frame (default: 10th frame)
- Detects faces with current MediaPipe Tasks FaceDetector API (with legacy solutions fallback)
- Crops with a 30% margin around the detected bounding box
- Saves crops to data/ffpp_faces/{real,fake}/<video>_<frame>.jpg
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path
from typing import List, Tuple, Optional
import cv2
import mediapipe as mp
from tqdm import tqdm

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DEFAULT_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract face crops from FaceForensics++ videos using MediaPipe."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="data/ffpp_videos",
        help="Root directory containing FF++ videos (or standard FF++ tree).",
    )
    parser.add_argument(
        "--real_dir",
        type=str,
        default=None,
        help="Optional explicit directory containing real/original videos.",
    )
    parser.add_argument(
        "--fake_dir",
        type=str,
        default=None,
        help="Optional explicit directory containing fake/manipulated videos.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/ffpp_faces",
        help="Directory where extracted faces will be saved (default: data/ffpp_faces).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=10,
        help="Extract face every N-th frame (default: 10).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.30,
        help="Margin around detected face box as a ratio (default: 0.30 for 30%% margin).",
    )
    parser.add_argument(
        "--min_confidence",
        type=float,
        default=0.50,
        help="Minimum face detection confidence for MediaPipe (default: 0.50).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="data/models/blaze_face_short_range.tflite",
        help="Path to BlazeFace tflite model for MediaPipe Tasks API.",
    )
    parser.add_argument(
        "--max_videos",
        type=int,
        default=None,
        help="Optional limit on number of videos to process per class (for quick tests).",
    )
    return parser.parse_args()


class FaceDetector:
    """
    Unified face detector supporting both modern MediaPipe Tasks API
    (mediapipe.tasks.vision.FaceDetector) and legacy mediapipe.solutions.
    """

    def __init__(self, min_confidence: float = 0.5, model_path: Optional[str] = None):
        self.min_confidence = min_confidence
        self.use_tasks_api = False
        self.detector = None

        # Check for modern MediaPipe Tasks API
        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
            self.use_tasks_api = True
            model_file = Path(model_path or "data/models/blaze_face_short_range.tflite")
            if not model_file.exists():
                model_file.parent.mkdir(parents=True, exist_ok=True)
                print(f"[Info] Downloading MediaPipe Face Detector model to {model_file}...")
                urllib.request.urlretrieve(DEFAULT_MODEL_URL, str(model_file))

            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            base_options = python.BaseOptions(model_asset_path=str(model_file))
            options = vision.FaceDetectorOptions(
                base_options=base_options,
                min_detection_confidence=self.min_confidence,
            )
            self.detector = vision.FaceDetector.create_from_options(options)
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
            # Legacy mediapipe.solutions fallback
            self.detector = mp.solutions.face_detection.FaceDetection(
                model_selection=0,
                min_detection_confidence=self.min_confidence,
            )
        else:
            raise RuntimeError(
                "Neither MediaPipe Tasks API nor legacy mp.solutions found in mediapipe installation."
            )

    def detect_best_face(self, frame_bgr) -> Optional[Tuple[int, int, int, int]]:
        """
        Detects faces in BGR frame and returns the bounding box of the primary
        (largest) face in pixel coordinates: (xmin, ymin, width, height).
        """
        h_frame, w_frame = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.use_tasks_api:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = self.detector.detect(mp_image)
            if not result.detections:
                return None

            # Pick detection with largest bounding box area
            best = max(
                result.detections,
                key=lambda d: d.bounding_box.width * d.bounding_box.height,
            )
            b = best.bounding_box
            return int(b.origin_x), int(b.origin_y), int(b.width), int(b.height)
        else:
            result = self.detector.process(frame_rgb)
            if not result.detections:
                return None

            best = max(
                result.detections,
                key=lambda d: d.location_data.relative_bounding_box.width
                * d.location_data.relative_bounding_box.height,
            )
            rel_box = best.location_data.relative_bounding_box
            xmin = int(rel_box.xmin * w_frame)
            ymin = int(rel_box.ymin * h_frame)
            w = int(rel_box.width * w_frame)
            h = int(rel_box.height * h_frame)
            return xmin, ymin, w, h

    def close(self):
        if hasattr(self.detector, "close"):
            self.detector.close()


def classify_video_path(path: Path) -> Optional[str]:
    """
    Infers whether a video path belongs to 'real' or 'fake' based on path components.
    Supports standard FaceForensics++ folder hierarchies and flat real/fake folders.
    """
    path_lower = str(path).lower()

    if (
        "original_sequences" in path_lower
        or "youtube" in path_lower
        or "/real/" in path_lower
        or "\\real\\" in path_lower
    ):
        return "real"
    if (
        "manipulated_sequences" in path_lower
        or "deepfakes" in path_lower
        or "face2face" in path_lower
        or "faceswap" in path_lower
        or "neuraltextures" in path_lower
        or "faceshifter" in path_lower
        or "/fake/" in path_lower
        or "\\fake\\" in path_lower
    ):
        return "fake"

    return None


def collect_videos(
    input_dir: Optional[str],
    real_dir: Optional[str],
    fake_dir: Optional[str],
) -> Tuple[List[Path], List[Path]]:
    """Collects real and fake video paths from directories."""
    real_videos: List[Path] = []
    fake_videos: List[Path] = []

    if real_dir and os.path.exists(real_dir):
        for root, _, files in os.walk(real_dir):
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    real_videos.append(p)

    if fake_dir and os.path.exists(fake_dir):
        for root, _, files in os.walk(fake_dir):
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    fake_videos.append(p)

    # If explicit dirs weren't provided, scan input_dir
    if not real_videos and not fake_videos and input_dir and os.path.exists(input_dir):
        input_path = Path(input_dir)
        for root, _, files in os.walk(input_path):
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    category = classify_video_path(p)
                    if category == "real":
                        real_videos.append(p)
                    elif category == "fake":
                        fake_videos.append(p)

    return sorted(real_videos), sorted(fake_videos)


def crop_face_with_margin(
    frame,
    box: Tuple[int, int, int, int],
    margin: float = 0.30,
) -> Optional[any]:
    """
    Crops face from frame with a 30% margin around the detected box.
    """
    h_orig, w_orig = frame.shape[:2]
    xmin, ymin, box_w, box_h = box

    if box_w <= 0 or box_h <= 0:
        return None

    pad_w = int(box_w * margin)
    pad_h = int(box_h * margin)

    crop_x1 = max(0, xmin - pad_w)
    crop_y1 = max(0, ymin - pad_h)
    crop_x2 = min(w_orig, xmin + box_w + pad_w)
    crop_y2 = min(h_orig, ymin + box_h + pad_h)

    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return None

    cropped = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if cropped.size == 0:
        return None

    return cropped


def process_video(
    video_path: Path,
    label: str,
    output_dir: Path,
    detector: FaceDetector,
    step: int = 10,
    margin: float = 0.30,
) -> int:
    """
    Processes a single video: samples every N-th frame, detects faces,
    crops with margin, and saves as data/ffpp_faces/{real,fake}/<video>_<frame>.jpg.
    """
    video_name = video_path.stem
    save_folder = output_dir / label
    save_folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[Warning] Unable to open video: {video_path}", file=sys.stderr)
        return 0

    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            face_box = detector.detect_best_face(frame)
            if face_box is not None:
                face_crop = crop_face_with_margin(frame, face_box, margin=margin)
                if face_crop is not None:
                    out_filename = f"{video_name}_{frame_idx:04d}.jpg"
                    out_path = save_folder / out_filename
                    cv2.imwrite(str(out_path), face_crop)
                    saved_count += 1

        frame_idx += 1

    cap.release()
    return saved_count


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)

    print("=" * 60)
    print(" DeepScan: FaceForensics++ Face Extraction")
    print("=" * 60)
    print(f"Sampling Step   : Every {args.step} frames")
    print(f"Bounding Margin : {int(args.margin * 100)}%")
    print(f"Output Directory: {output_dir}")

    real_videos, fake_videos = collect_videos(
        input_dir=args.input_dir,
        real_dir=args.real_dir,
        fake_dir=args.fake_dir,
    )

    if args.max_videos is not None:
        real_videos = real_videos[: args.max_videos]
        fake_videos = fake_videos[: args.max_videos]

    print(f"Found {len(real_videos)} real video(s) and {len(fake_videos)} fake video(s).")

    if len(real_videos) == 0 and len(fake_videos) == 0:
        print("\n[Notice] No videos found. Expected locations:")
        print(f"  - {args.input_dir}/real and {args.input_dir}/fake")
        print("  - Or standard FF++ directories: original_sequences/ and manipulated_sequences/")
        print("  - Or pass --real_dir <path> and --fake_dir <path> explicitly.")
        return

    # Initialize FaceDetector (Modern Tasks API or fallback)
    detector = FaceDetector(
        min_confidence=args.min_confidence,
        model_path=args.model_path,
    )

    total_crops = 0
    try:
        if real_videos:
            print("\nProcessing REAL videos...")
            for v_path in tqdm(real_videos, desc="Real Videos"):
                saved = process_video(
                    video_path=v_path,
                    label="real",
                    output_dir=output_dir,
                    detector=detector,
                    step=args.step,
                    margin=args.margin,
                )
                total_crops += saved

        if fake_videos:
            print("\nProcessing FAKE videos...")
            for v_path in tqdm(fake_videos, desc="Fake Videos"):
                saved = process_video(
                    video_path=v_path,
                    label="fake",
                    output_dir=output_dir,
                    detector=detector,
                    step=args.step,
                    margin=args.margin,
                )
                total_crops += saved
    finally:
        detector.close()

    print("\n" + "=" * 60)
    print(f"Extraction completed! Total face crops saved: {total_crops}")
    print(f"Results stored under: {output_dir}/real and {output_dir}/fake")
    print("=" * 60)


if __name__ == "__main__":
    main()
