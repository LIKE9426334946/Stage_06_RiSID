import random
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


SOURCE_SIZE = (1024, 1024)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def paired_filenames(image_dir, mask_dir):
    for directory in (image_dir, mask_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {directory}")

    filenames = sorted(
        path.relative_to(image_dir)
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not filenames:
        raise ValueError(f"No images found in {image_dir}")

    missing = [name for name in filenames if not (mask_dir / name.with_suffix(".png")).is_file()]
    if missing:
        examples = ", ".join(str(name.with_suffix(".png")) for name in missing[:5])
        raise FileNotFoundError(f"Missing {len(missing)} masks in {mask_dir}. Examples: {examples}")
    return filenames


def _video_group(name: Path):
    # RiSID names encode the video prefix, followed by frame, class and instance numbers.
    parts = name.stem.rsplit("_", 3)
    if len(parts) == 4 and all(part.isdecimal() for part in parts[1:]):
        return "video", parts[0]
    return "image", name.as_posix()


def split_filenames(filenames, val_fraction, seed):
    if not 0 < val_fraction < 1:
        raise ValueError("training.val_fraction must be between 0 and 1")

    groups = {}
    for name in filenames:
        groups.setdefault(_video_group(name), []).append(name)
    groups = list(groups.values())
    if len(groups) < 2:
        raise ValueError("At least two source video or image groups are required for a train/val split")

    random.Random(seed).shuffle(groups)
    cumulative_sizes = list(accumulate(map(len, groups)))
    target = len(filenames) * val_fraction
    split_at = min(range(1, len(groups)), key=lambda index: abs(cumulative_sizes[index - 1] - target))

    train = [name for group in groups[split_at:] for name in group]
    val = [name for group in groups[:split_at] for name in group]
    return train, val


def _tiles(tensor, height, width):
    channels = tensor.shape[0]
    grid = tensor.unfold(1, height, height).unfold(2, width, width)
    return grid.permute(1, 2, 0, 3, 4).reshape(-1, channels, height, width)


class RiSIDTiles(Dataset):
    def __init__(self, image_dir, mask_dir, filenames, tile_size, num_classes, augment=False):
        self.height, self.width = tile_size
        source_height, source_width = SOURCE_SIZE
        if not (
            self.height > 0
            and self.width > 0
            and source_height % self.height == 0
            and source_width % self.width == 0
        ):
            raise ValueError(f"Tile size {tile_size} must divide source size {SOURCE_SIZE}")

        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.filenames = filenames
        self.num_classes = num_classes
        self.augment = augment
        self.tiles_per_image = (source_height // self.height) * (source_width // self.width)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        name = self.filenames[index]
        with Image.open(self.image_dir / name) as source:
            image = np.array(source.convert("RGB"))
        with Image.open(self.mask_dir / name.with_suffix(".png")) as source:
            mask = np.array(source)

        if image.shape[:2] != SOURCE_SIZE or mask.shape != SOURCE_SIZE:
            raise ValueError(
                f"{name} needs a {SOURCE_SIZE} RGB image and a same-size single-channel mask. "
                f"Got image {image.shape} and mask {mask.shape}."
            )
        if mask.min() < 0 or mask.max() >= self.num_classes:
            raise ValueError(f"Mask for {name} must contain class IDs in [0, {self.num_classes - 1}]")

        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask.astype(np.uint8, copy=False)).unsqueeze(0)
        if self.augment and torch.rand(()).item() < 0.5:
            image = image.flip(-1)
            mask = mask.flip(-1)

        image_tiles = _tiles(image, self.height, self.width)
        mask_tiles = _tiles(mask, self.height, self.width).squeeze(1)
        return image_tiles, mask_tiles
