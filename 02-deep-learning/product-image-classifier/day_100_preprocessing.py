from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from day_99_dataset import (
    DEFAULT_CATEGORIES,
    SyntheticProductImageDataset,
    build_label_map,
    build_product_dataloaders,
)


DEFAULT_RGB_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_RGB_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def compute_dataset_channel_stats(dataset: Dataset) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Computes per-channel mean and std across a dataset of (C, H, W) float tensors in [0, 1]."""
    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    pixel_count = 0

    for idx in range(len(dataset)):
        img_chw, _ = dataset[idx]
        if img_chw.ndim != 3 or img_chw.shape[0] != 3:
            raise ValueError(f"Expected (3, H, W) tensor, got shape {tuple(img_chw.shape)}")

        h, w = img_chw.shape[1], img_chw.shape[2]
        pixels_per_channel = h * w
        flat = img_chw.to(dtype=torch.float64).reshape(3, -1)

        channel_sum += flat.sum(dim=1)
        channel_sq_sum += (flat ** 2).sum(dim=1)
        pixel_count += pixels_per_channel

    mean = channel_sum / pixel_count
    var = torch.clamp((channel_sq_sum / pixel_count) - (mean ** 2), min=1e-12)
    std = torch.sqrt(var)

    mean_tuple = (float(mean[0].item()), float(mean[1].item()), float(mean[2].item()))
    std_tuple = (float(std[0].item()), float(std[1].item()), float(std[2].item()))
    return mean_tuple, std_tuple


def normalize_chw_tensor(
    img_chw: torch.Tensor,
    mean: Sequence[float] = DEFAULT_RGB_MEAN,
    std: Sequence[float] = DEFAULT_RGB_STD,
) -> torch.Tensor:
    """Applies (x - mean) / std per channel to a float32 (3, H, W) tensor."""
    mean_t = torch.tensor(mean, dtype=img_chw.dtype, device=img_chw.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=img_chw.dtype, device=img_chw.device).view(3, 1, 1)
    return (img_chw - mean_t) / std_t


def preprocess_pil_image(
    pil_img: Image.Image,
    img_size: int = 64,
    mean: Sequence[float] = DEFAULT_RGB_MEAN,
    std: Sequence[float] = DEFAULT_RGB_STD,
) -> torch.Tensor:
    """Deterministic inference/validation transform: PIL image -> normalized (3, H, W) float32 tensor."""
    resized = pil_img.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr_hwc = np.asarray(resized, dtype=np.float32) / 255.0
    tensor_chw = torch.from_numpy(arr_hwc).permute(2, 0, 1).contiguous()
    return normalize_chw_tensor(tensor_chw, mean=mean, std=std)


class PreprocessedProductDataset(Dataset):
    """Applies optional training-only augmentation and channel normalization to a base image dataset."""

    def __init__(
        self,
        base_dataset: Dataset,
        is_train: bool = False,
        mean: Sequence[float] = DEFAULT_RGB_MEAN,
        std: Sequence[float] = DEFAULT_RGB_STD,
        seed: int = 42,
    ):
        self.base_dataset = base_dataset
        self.is_train = is_train
        self.mean = tuple(float(v) for v in mean)
        self.std = tuple(float(v) for v in std)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_chw, label = self.base_dataset[idx]
        x = img_chw.clone().to(dtype=torch.float32)

        if self.is_train:
            # 1. Random horizontal flip
            if self.rng.random() < 0.5:
                x = torch.flip(x, dims=[2])

            # 2. Small spatial shift (-2 to +2 pixels) with edge clamping
            shift_h = int(self.rng.integers(-2, 3))
            shift_w = int(self.rng.integers(-2, 3))
            if shift_h != 0 or shift_w != 0:
                x = torch.roll(x, shifts=(shift_h, shift_w), dims=(1, 2))

            # 3. Gentle brightness scaling in [0.90, 1.10], clamped back to [0.0, 1.0] before norm
            brightness_scale = float(self.rng.uniform(0.90, 1.10))
            x = torch.clamp(x * brightness_scale, 0.0, 1.0)

        x_norm = normalize_chw_tensor(x, mean=self.mean, std=self.std)
        target = label.to(dtype=torch.long) if isinstance(label, torch.Tensor) else torch.tensor(label, dtype=torch.long)
        return x_norm, target


def build_preprocessed_dataloaders(
    data_root: str = "data/products",
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    img_size: int = 64,
    batch_size: int = 32,
    use_dataset_stats: bool = False,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, dict[str, int], dict[int, str], tuple[float, float, float], tuple[float, float, float], str]:
    """Builds preprocessed train and validation DataLoaders plus normalization stats."""
    raw_train_loader, raw_val_loader, label_to_idx, idx_to_label, source = build_product_dataloaders(
        data_root=data_root,
        categories=categories,
        img_size=img_size,
        batch_size=batch_size,
    )

    if use_dataset_stats:
        mean, std = compute_dataset_channel_stats(raw_train_loader.dataset)
    else:
        mean, std = DEFAULT_RGB_MEAN, DEFAULT_RGB_STD

    train_ds = PreprocessedProductDataset(
        raw_train_loader.dataset, is_train=True, mean=mean, std=std, seed=seed
    )
    val_ds = PreprocessedProductDataset(
        raw_val_loader.dataset, is_train=False, mean=mean, std=std, seed=seed + 1000
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, label_to_idx, idx_to_label, mean, std, source


if __name__ == "__main__":
    train_loader, val_loader, label_to_idx, idx_to_label, mean, std, source = build_preprocessed_dataloaders(
        img_size=64, batch_size=16, use_dataset_stats=True, seed=42
    )
    batch_x, batch_y = next(iter(train_loader))

    # Also test PIL inference transform on a synthetic RGB image
    dummy_rgb = Image.fromarray(np.full((128, 128, 3), 180, dtype=np.uint8), mode="RGB")
    single_tensor = preprocess_pil_image(dummy_rgb, img_size=64, mean=mean, std=std)

    print("--- Day 100: Product Image Preprocessing Pipeline ---")
    print(f"Source:           {source}")
    print(f"Categories:       {list(label_to_idx.keys())}")
    print(f"Train RGB mean:   {[round(v, 4) for v in mean]}")
    print(f"Train RGB std:    {[round(v, 4) for v in std]}")
    print(f"Train batch X:    shape={tuple(batch_x.shape)}, dtype={batch_x.dtype}, min={batch_x.min():.2f}, max={batch_x.max():.2f}")
    print(f"Train batch y:    shape={tuple(batch_y.shape)}, dtype={batch_y.dtype}")
    print(f"Single PIL tensor:shape={tuple(single_tensor.shape)}, dtype={single_tensor.dtype}")