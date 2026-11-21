"""
src/data/dataset.py

PyTorch Dataset and Video-level split generation for Deepfake Detection.
- Samples returned: (image, label, video_id)
- Standard resolution: 299x299
- Normalized to [-1, 1]
- Augmentations enabled for train split only
- make_official_split(): Uses official FaceForensics++ train.json, val.json, test.json.
- make_split(): Splits by VIDEO (70/15/15) as a random fallback.
"""

import json
import os
import re
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union, Set
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Label mapping convention
LABEL_MAP = {
    "real": 0,
    "fake": 1,
}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def get_transforms(split: str = "train", image_size: int = 299) -> transforms.Compose:
    """
    Returns torchvision transforms for deepfake detection.
    
    Normalizes images strictly to [-1, 1]:
      (x - 0.5) / 0.5 -> maps [0.0, 1.0] to [-1.0, 1.0]

    Args:
        split (str): 'train', 'val', or 'test'. Augmentations are applied to 'train' only.
        image_size (int): Target width and height (default: 299 for Xception / deepfake models).
    """
    if split.lower() == "train":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])


def parse_video_id(filename_or_path: Union[str, Path]) -> str:
    """
    Extracts the video identifier (method + video name) from an extracted face crop filename.
    Format expected: <method>_<video>_<frame>.jpg
      - 'real_123_00010.jpg' -> 'real_123'
      - 'Deepfakes_123_456_00010.jpg' -> 'Deepfakes_123_456'
      - 'Face2Face_123_456_00010.jpg' -> 'Face2Face_123_456'
      - '001_0010.jpg' -> '001' (legacy fallback)
    """
    stem = Path(filename_or_path).stem
    if "_" in stem:
        # Split on the last underscore to isolate the frame index
        video_id, _ = stem.rsplit("_", 1)
        return video_id
    return stem


class DeepFakeDataset(Dataset):
    """
    FaceForensics++ / Deepfake Face Dataset.
    
    Returns:
        tuple: (image_tensor, label_int, video_id_str)
          - image_tensor: torch.FloatTensor of shape (3, 299, 299) in [-1, 1]
          - label_int: 0 for real, 1 for fake
          - video_id_str: identifier of the source video (method + video name)
    """

    def __init__(
        self,
        samples: List[Tuple[str, int, str]],
        transform: Optional[transforms.Compose] = None,
    ):
        """
        Args:
            samples: List of (image_path, label, video_id) tuples.
            transform: Optional torchvision transform to apply.
        """
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        img_path, label, video_id = self.samples[idx]

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label, video_id

    def get_video_ids(self) -> List[str]:
        """Returns the list of unique video IDs represented in this dataset."""
        return sorted(list(set(vid for _, _, vid in self.samples)))

    def summary(self) -> Dict[str, int]:
        """Returns summary counts of samples and unique videos by class."""
        real_samples = [s for s in self.samples if s[1] == 0]
        fake_samples = [s for s in self.samples if s[1] == 1]
        real_videos = set(s[2] for s in real_samples)
        fake_videos = set(s[2] for s in fake_samples)
        return {
            "total_frames": len(self.samples),
            "real_frames": len(real_samples),
            "fake_frames": len(fake_samples),
            "total_videos": len(real_videos) + len(fake_videos),
            "real_videos": len(real_videos),
            "fake_videos": len(fake_videos),
        }


def make_official_split(
    data_dir: Union[str, Path] = "data/ffpp_faces",
    splits_dir: Union[str, Path] = "data/splits",
    image_size: int = 299,
    hold_out_method: Optional[str] = None,
) -> Tuple[DeepFakeDataset, DeepFakeDataset, DeepFakeDataset]:
    """
    Creates train, validation, and test datasets based on the official FaceForensics++ splits.

    Reads data/splits/{train,val,test}.json (lists of ID pairs):
    - Real video "123" (e.g. real_123_00010.jpg) belongs to the split containing "123".
    - Fake videos "123_456" and "456_123" belong to the split containing the pair [123, 456].
    - Video IDs are preserved as method + video name (e.g. 'real_123', 'Deepfakes_123_456').
    - If hold_out_method is specified, that manipulation method's fake videos are excluded from train and val,
      while preserving all real videos and keeping all test videos for held-out evaluation.

    Args:
        data_dir: Directory containing 'real' and 'fake' subfolders with face crops.
        splits_dir: Directory containing train.json, val.json, test.json.
        image_size: Target image size (default: 299).
        hold_out_method: Optional manipulation method to hold out from train and val
                         (e.g. 'Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures').

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    data_dir = Path(data_dir)
    splits_dir = Path(splits_dir)
    hold_out_lower = (
        hold_out_method.strip().lower()
        if hold_out_method and hold_out_method.strip().lower() != "none"
        else None
    )

    # 1. Load official split definitions
    split_names = ["train", "val", "test"]
    real_id_to_split: Dict[str, str] = {}
    fake_pair_to_split: Dict[str, str] = {}

    for s_name in split_names:
        json_file = splits_dir / f"{s_name}.json"
        if not json_file.exists():
            raise FileNotFoundError(f"Official split file not found: {json_file}")

        with open(json_file, "r") as f:
            pairs = json.load(f)

        for p in pairs:
            id1 = str(p[0])
            id2 = str(p[1])
            real_id_to_split[id1] = s_name
            real_id_to_split[id2] = s_name
            fake_pair_to_split[f"{id1}_{id2}"] = s_name
            fake_pair_to_split[f"{id2}_{id1}"] = s_name

    valid_extensions = {".jpg", ".jpeg", ".png"}
    split_samples: Dict[str, List[Tuple[str, int, str]]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    # 2. Process real face crops (keep all real videos)
    real_dir = data_dir / "real"
    if real_dir.exists():
        for entry in os.scandir(real_dir):
            if entry.is_file() and Path(entry.name).suffix.lower() in valid_extensions:
                vid = parse_video_id(entry.name)  # e.g. 'real_123' or '123'
                raw_id = vid[len("real_"):] if vid.startswith("real_") else vid
                split = real_id_to_split.get(raw_id, "train")
                split_samples[split].append((entry.path, LABEL_MAP["real"], vid))

    # 3. Process fake face crops
    fake_dir = data_dir / "fake"
    if fake_dir.exists():
        for entry in os.scandir(fake_dir):
            if entry.is_file() and Path(entry.name).suffix.lower() in valid_extensions:
                vid = parse_video_id(entry.name)  # e.g. 'Deepfakes_123_456' or '123_456'
                tokens = vid.split("_")
                vid_method = tokens[0] if len(tokens) >= 2 else "fake"

                if len(tokens) >= 3:
                    pair_str = f"{tokens[-2]}_{tokens[-1]}"
                elif len(tokens) == 2:
                    pair_str = f"{tokens[0]}_{tokens[1]}"
                else:
                    pair_str = vid

                split = fake_pair_to_split.get(pair_str)
                if split is None:
                    # Fallback check if first ID is in real_id_to_split
                    first_id = tokens[-2] if len(tokens) >= 3 else tokens[0]
                    split = real_id_to_split.get(first_id, "train")

                # If hold_out_method is active, exclude this method's fake videos from train & val
                if hold_out_lower and vid_method.lower() == hold_out_lower:
                    if split in ["train", "val"]:
                        continue

                split_samples[split].append((entry.path, LABEL_MAP["fake"], vid))

    # 4. Instantiate datasets with appropriate transforms
    train_dataset = DeepFakeDataset(
        samples=split_samples["train"],
        transform=get_transforms(split="train", image_size=image_size),
    )
    val_dataset = DeepFakeDataset(
        samples=split_samples["val"],
        transform=get_transforms(split="val", image_size=image_size),
    )
    test_dataset = DeepFakeDataset(
        samples=split_samples["test"],
        transform=get_transforms(split="test", image_size=image_size),
    )

    return train_dataset, val_dataset, test_dataset


def make_split(
    data_dir: Union[str, Path] = "data/ffpp_faces",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    image_size: int = 299,
    hold_out_method: Optional[str] = None,
) -> Tuple[DeepFakeDataset, DeepFakeDataset, DeepFakeDataset]:
    """
    Creates train, validation, and test datasets by partitioning VIDEO IDs (70/15/15).
    Ensures zero frame leakage across splits.
    Used as a fallback when official split JSON files are not present.
    If hold_out_method is specified, that method's fake videos are excluded from train and val.
    """
    data_dir = Path(data_dir)
    assert np.isclose(
        train_ratio + val_ratio + test_ratio, 1.0
    ), f"Split ratios must sum to 1.0 (got {train_ratio + val_ratio + test_ratio})"

    hold_out_lower = (
        hold_out_method.strip().lower()
        if hold_out_method and hold_out_method.strip().lower() != "none"
        else None
    )

    valid_extensions = {".jpg", ".jpeg", ".png"}

    grouped: Dict[str, Dict[str, List[str]]] = {"real": {}, "fake": {}}

    for label_name in ["real", "fake"]:
        class_folder = data_dir / label_name
        if not class_folder.exists():
            continue

        for entry in os.scandir(class_folder):
            if entry.is_file() and Path(entry.name).suffix.lower() in valid_extensions:
                vid = parse_video_id(entry.name)
                grouped[label_name].setdefault(vid, []).append(entry.path)

    rng = np.random.RandomState(seed)

    split_samples: Dict[str, List[Tuple[str, int, str]]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    # Stratified video-level splitting for each class
    for label_name in ["real", "fake"]:
        label_int = LABEL_MAP[label_name]
        video_ids = sorted(list(grouped[label_name].keys()))

        if not video_ids:
            continue

        # Shuffle unique video IDs deterministically
        shuffled_ids = rng.permutation(video_ids).tolist()

        n_total = len(shuffled_ids)
        n_train = int(round(train_ratio * n_total))
        n_val = int(round(val_ratio * n_total))
        n_test = n_total - n_train - n_val

        if n_test < 0:
            n_test = 0
            n_val = n_total - n_train

        train_vids = set(shuffled_ids[:n_train])
        val_vids = set(shuffled_ids[n_train : n_train + n_val])
        test_vids = set(shuffled_ids[n_train + n_val :])

        is_fake = (label_name == "fake")

        for vid, frame_paths in grouped[label_name].items():
            vid_method = vid.split("_")[0].lower() if is_fake else ""
            is_held_out = (hold_out_lower is not None and is_fake and vid_method == hold_out_lower)

            for f_path in frame_paths:
                item = (f_path, label_int, vid)
                if vid in train_vids:
                    if not is_held_out:
                        split_samples["train"].append(item)
                elif vid in val_vids:
                    if not is_held_out:
                        split_samples["val"].append(item)
                elif vid in test_vids:
                    split_samples["test"].append(item)

    train_dataset = DeepFakeDataset(
        samples=split_samples["train"],
        transform=get_transforms(split="train", image_size=image_size),
    )
    val_dataset = DeepFakeDataset(
        samples=split_samples["val"],
        transform=get_transforms(split="val", image_size=image_size),
    )
    test_dataset = DeepFakeDataset(
        samples=split_samples["test"],
        transform=get_transforms(split="test", image_size=image_size),
    )

    return train_dataset, val_dataset, test_dataset


def create_dataloaders(
    train_dataset: DeepFakeDataset,
    val_dataset: DeepFakeDataset,
    test_dataset: DeepFakeDataset,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Convenience helper to create PyTorch DataLoaders for train, val, and test splits.
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
