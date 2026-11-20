"""
src/data/dataset.py

PyTorch Dataset and Video-level split generation for Deepfake Detection.
- Samples returned: (image, label, video_id)
- Standard resolution: 299x299
- Normalized to [-1, 1]
- Augmentations enabled for train split only
- make_split(): Splits by VIDEO (70/15/15) to prevent frame leakage across splits.
"""

import os
import re
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union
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
    Extracts the video identifier from an extracted face crop filename.
    Format expected: <video>_<frame>.jpg (e.g. '001_0010.jpg' -> '001')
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
          - video_id_str: identifier of the source video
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


def make_split(
    data_dir: Union[str, Path] = "data/ffpp_faces",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    image_size: int = 299,
) -> Tuple[DeepFakeDataset, DeepFakeDataset, DeepFakeDataset]:
    """
    Creates train, validation, and test datasets by partitioning VIDEO IDs (70/15/15).
    Ensures zero frame leakage across splits.
    
    Augmentations are applied to the training set only.
    Validation and test sets use evaluation transforms (resize + [-1, 1] normalization).

    Args:
        data_dir: Path to directory containing 'real' and 'fake' subfolders with face crops.
        train_ratio: Fraction of videos for training (default: 0.70).
        val_ratio: Fraction of videos for validation (default: 0.15).
        test_ratio: Fraction of videos for testing (default: 0.15).
        seed: Random seed for deterministic video partitioning.
        image_size: Image resolution (default: 299).

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    data_dir = Path(data_dir)
    assert np.isclose(
        train_ratio + val_ratio + test_ratio, 1.0
    ), f"Split ratios must sum to 1.0 (got {train_ratio + val_ratio + test_ratio})"

    valid_extensions = {".jpg", ".jpeg", ".png"}

    # Group frame paths by video_id for each class
    # structure: { "real": { video_id: [img_paths...] }, "fake": { video_id: [img_paths...] } }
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
        # Ensure remaining go to test
        n_test = n_total - n_train - n_val

        # Edge cases for small video counts
        if n_test < 0:
            n_test = 0
            n_val = n_total - n_train

        train_vids = set(shuffled_ids[:n_train])
        val_vids = set(shuffled_ids[n_train : n_train + n_val])
        test_vids = set(shuffled_ids[n_train + n_val :])

        # Distribute frames into splits based on video ownership
        for vid, frame_paths in grouped[label_name].items():
            for f_path in frame_paths:
                item = (f_path, label_int, vid)
                if vid in train_vids:
                    split_samples["train"].append(item)
                elif vid in val_vids:
                    split_samples["val"].append(item)
                elif vid in test_vids:
                    split_samples["test"].append(item)

    # Instantiate datasets with appropriate transforms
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
