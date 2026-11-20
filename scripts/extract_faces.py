#!/usr/bin/env python3
"""
scripts/extract_faces.py

Extracts face crops from FaceForensics++ (FF++) videos using MediaPipe.
Supports:
- Official FF++ layout:
    Real: original_sequences/youtube/c23/videos/<video>.mp4
    Fake: manipulated_sequences/{Deepfakes,Face2Face,FaceSwap,NeuralTextures}/c23/videos/<id1_id2>.mp4
- Evenly spaced sampling via --frames_per_video:
    Defaults to 32 frames for real videos and 8 frames per fake video (keeping classes balanced).
- Unique filename prefixing by method:
    e.g. real_123_00010.jpg, Deepfakes_123_456_00010.jpg
    Saves directly into data/ffpp_faces/{real,fake}/ with zero collisions.
- Resume capability (--resume):
    Skips videos already extracted so processing can be paused and restarted.
- MediaPipe Tasks API with automatic model caching and legacy fallback.
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Set
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DEFAULT_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

FFPP_FAKE_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]


class VideoItem:
    """Represents a video to be processed."""

    def __init__(self, path: Path, category: str, method: str, video_name: str):
        self.path = Path(path)
        self.category = category  # 'real' or 'fake'
        self.method = method      # 'real', 'Deepfakes', 'Face2Face', etc.
        self.video_name = video_name  # e.g. '033' or '033_097'

    @property
    def video_id(self) -> str:
        """Unique video identifier: method + video name."""
        return f"{self.method}_{self.video_name}"

    def __repr__(self):
        return f"VideoItem({self.video_id}, category={self.category})"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract face crops from FaceForensics++ videos using MediaPipe."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"C:\FF" if os.path.exists(r"C:\FF") else "data/ffpp_videos",
        help="Root directory of FF++ dataset (default: C:\\FF if exists, else data/ffpp_videos).",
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
        "--frames_per_video",
        type=int,
        default=None,
        help="Evenly spaced frames to extract per video. If not specified, defaults to 32 for real and 8 for fake.",
    )
    parser.add_argument(
        "--real_frames_per_video",
        type=int,
        default=32,
        help="Evenly spaced frames to extract per real video (default: 32).",
    )
    parser.add_argument(
        "--fake_frames_per_video",
        type=int,
        default=8,
        help="Evenly spaced frames to extract per fake video (default: 8, balancing 4 methods to 32).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=10,
        help="Extract face every N-th frame if frame count cannot be determined (default: 10).",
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
        "--resume",
        action="store_true",
        default=False,
        help="Skip videos that already have extracted face crops in output_dir.",
    )
    parser.add_argument(
        "--max_videos",
        type=int,
        default=None,
        help="Optional limit on number of videos to process per class/method (for quick tests).",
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


def crop_face_with_margin(
    frame,
    box: Tuple[int, int, int, int],
    margin: float = 0.30,
) -> Optional[np.ndarray]:
    """Crops face from frame with a margin around the detected box."""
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


def identify_method_and_category(video_path: Path) -> Tuple[str, str]:
    """
    Identifies the category ('real' or 'fake') and manipulation method for a video file.
    """
    path_str = str(video_path)
    path_lower = path_str.lower()

    # Check for real sequences
    if "original_sequences" in path_lower or "\\real\\" in path_lower or "/real/" in path_lower:
        return "real", "real"

    # Check for manipulation methods
    for method in FFPP_FAKE_METHODS:
        if method.lower() in path_lower:
            return "fake", method

    # Fallback checks
    if "manipulated_sequences" in path_lower or "\\fake\\" in path_lower or "/fake/" in path_lower:
        # Try to infer method name from parent directories
        parts = video_path.parts
        for p in parts:
            for m in FFPP_FAKE_METHODS:
                if m.lower() == p.lower():
                    return "fake", m
        return "fake", "fake"

    return "unknown", "unknown"


def collect_videos(
    input_dir: Optional[str],
    real_dir: Optional[str],
    fake_dir: Optional[str],
    max_videos: Optional[int] = None,
) -> Tuple[List[VideoItem], Dict[str, List[VideoItem]]]:
    """
    Collects real and fake videos organized by method.
    Returns:
      (real_video_items, dict_of_fake_items_by_method)
    """
    real_items: List[VideoItem] = []
    fake_items_by_method: Dict[str, List[VideoItem]] = {}

    def add_video(p: Path):
        cat, method = identify_method_and_category(p)
        if cat == "real":
            real_items.append(VideoItem(p, cat, method, p.stem))
        elif cat == "fake":
            fake_items_by_method.setdefault(method, []).append(
                VideoItem(p, cat, method, p.stem)
            )

    # 1. Explicit directories
    if real_dir and os.path.exists(real_dir):
        for root, _, files in os.walk(real_dir):
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    real_items.append(VideoItem(p, "real", "real", p.stem))

    if fake_dir and os.path.exists(fake_dir):
        for root, _, files in os.walk(fake_dir):
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    cat, method = identify_method_and_category(p)
                    method = method if method != "unknown" else "fake"
                    fake_items_by_method.setdefault(method, []).append(
                        VideoItem(p, "fake", method, p.stem)
                    )

    # 2. FF++ Root / input_dir scan
    if not real_items and not fake_items_by_method and input_dir and os.path.exists(input_dir):
        input_path = Path(input_dir)
        for root, _, files in os.walk(input_path):
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    add_video(p)

    # Sort deterministically by filename
    real_items.sort(key=lambda x: x.video_name)
    for method in fake_items_by_method:
        fake_items_by_method[method].sort(key=lambda x: x.video_name)

    # Apply max_videos limit per class/method
    if max_videos is not None:
        real_items = real_items[:max_videos]
        for method in fake_items_by_method:
            fake_items_by_method[method] = fake_items_by_method[method][:max_videos]

    return real_items, fake_items_by_method


def get_existing_video_ids(output_dir: Path) -> Set[str]:
    """
    Scans output_dir/{real,fake} and extracts already processed video prefixes:
    e.g. 'real_033' or 'Deepfakes_033_097'.
    """
    existing_ids = set()
    for cat in ["real", "fake"]:
        cat_dir = output_dir / cat
        if cat_dir.exists():
            for entry in os.scandir(cat_dir):
                if entry.is_file() and entry.name.lower().endswith((".jpg", ".png", ".jpeg")):
                    stem = Path(entry.name).stem
                    if "_" in stem:
                        vid, _ = stem.rsplit("_", 1)
                        existing_ids.add(vid)
    return existing_ids


def process_video(
    item: VideoItem,
    output_dir: Path,
    detector: FaceDetector,
    num_frames: int,
    step: int = 10,
    margin: float = 0.30,
) -> int:
    """
    Extracts evenly spaced frames from a video, detects faces,
    crops with margin, and saves as:
      output_dir/{real,fake}/<method>_<video_name>_<frame:05d>.jpg
    """
    save_folder = output_dir / item.category
    save_folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(item.path))
    if not cap.isOpened():
        print(f"[Warning] Unable to open video: {item.path}", file=sys.stderr)
        return 0

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Calculate evenly spaced frame indices
    if total_video_frames > 0 and num_frames > 0:
        if total_video_frames <= num_frames:
            target_indices = sorted(list(range(total_video_frames)))
        else:
            target_indices = sorted(list(set(
                np.linspace(0, total_video_frames - 1, num_frames, dtype=int).tolist()
            )))
        target_indices_set = set(target_indices)
        max_target_idx = max(target_indices)
    else:
        target_indices_set = None
        max_target_idx = None

    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        should_process = False
        if target_indices_set is not None:
            if frame_idx in target_indices_set:
                should_process = True
        else:
            if frame_idx % step == 0 and (num_frames is None or saved_count < num_frames):
                should_process = True

        if should_process:
            face_box = detector.detect_best_face(frame)
            if face_box is not None:
                face_crop = crop_face_with_margin(frame, face_box, margin=margin)
                if face_crop is not None:
                    # Prefix every crop filename with method: <method>_<video_name>_<frame:05d>.jpg
                    out_filename = f"{item.method}_{item.video_name}_{frame_idx:05d}.jpg"
                    out_path = save_folder / out_filename
                    cv2.imwrite(str(out_path), face_crop)
                    saved_count += 1

        if max_target_idx is not None and frame_idx >= max_target_idx:
            break

        frame_idx += 1

    cap.release()
    return saved_count


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)

    # Determine frame counts per video
    if args.frames_per_video is not None:
        real_frames_count = args.frames_per_video
        fake_frames_count = args.frames_per_video
    else:
        real_frames_count = args.real_frames_per_video  # default 32
        fake_frames_count = args.fake_frames_per_video  # default 8

    print("=" * 65)
    print(" DeepScan: Official FaceForensics++ Face Extraction")
    print("=" * 65)
    print(f"Input Directory  : {args.input_dir}")
    print(f"Output Directory : {output_dir}")
    print(f"Real Frames/Vid  : {real_frames_count} (evenly spaced)")
    print(f"Fake Frames/Vid  : {fake_frames_count} (evenly spaced per method)")
    print(f"Resume Mode      : {args.resume}")
    print(f"Max Videos/Group : {args.max_videos if args.max_videos else 'All'}")

    real_videos, fake_videos_by_method = collect_videos(
        input_dir=args.input_dir,
        real_dir=args.real_dir,
        fake_dir=args.fake_dir,
        max_videos=args.max_videos,
    )

    total_fake_videos = sum(len(v) for v in fake_videos_by_method.values())
    method_breakdown = ", ".join(f"{len(v)} {m}" for m, v in sorted(fake_videos_by_method.items()))

    print(f"\nDiscovered Videos:")
    print(f"  Real Videos : {len(real_videos)}")
    print(f"  Fake Videos : {total_fake_videos} ({method_breakdown if method_breakdown else 'None'})")

    if not real_videos and not total_fake_videos:
        print("\n[Notice] No videos found. Please check input paths.")
        return

    # Check already extracted video IDs if resume is enabled
    existing_video_ids = get_existing_video_ids(output_dir) if args.resume else set()
    if args.resume and existing_video_ids:
        print(f"Found {len(existing_video_ids)} previously extracted video(s).")

    # Initialize FaceDetector
    detector = FaceDetector(
        min_confidence=args.min_confidence,
        model_path=args.model_path,
    )

    total_crops_saved = 0
    total_skipped = 0

    try:
        # 1. Process Real Videos
        if real_videos:
            print(f"\nExtracting faces from REAL videos ({real_frames_count} frames/video)...")
            for item in tqdm(real_videos, desc="Real Videos"):
                if args.resume and item.video_id in existing_video_ids:
                    total_skipped += 1
                    continue
                saved = process_video(
                    item=item,
                    output_dir=output_dir,
                    detector=detector,
                    num_frames=real_frames_count,
                    step=args.step,
                    margin=args.margin,
                )
                total_crops_saved += saved

        # 2. Process Fake Videos by Method
        if fake_videos_by_method:
            for method, items in sorted(fake_videos_by_method.items()):
                print(f"\nExtracting faces from FAKE ({method}) videos ({fake_frames_count} frames/video)...")
                for item in tqdm(items, desc=f"Fake ({method})"):
                    if args.resume and item.video_id in existing_video_ids:
                        total_skipped += 1
                        continue
                    saved = process_video(
                        item=item,
                        output_dir=output_dir,
                        detector=detector,
                        num_frames=fake_frames_count,
                        step=args.step,
                        margin=args.margin,
                    )
                    total_crops_saved += saved

    finally:
        detector.close()

    print("\n" + "=" * 65)
    print(f"Extraction Completed!")
    print(f"New face crops saved : {total_crops_saved}")
    if args.resume:
        print(f"Videos skipped       : {total_skipped} (already extracted)")
    print(f"Saved to             : {output_dir}/real and {output_dir}/fake")
    print("=" * 65)


if __name__ == "__main__":
    main()
