from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


DEFAULT_CATEGORIES: list[str] = [
    "electronics",
    "food",
    "fashion",
    "household",
]
VALID_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp"}


def build_label_map(categories: Sequence[str] = DEFAULT_CATEGORIES) -> tuple[dict[str, int], dict[int, str]]:
    """Creates deterministic forward and reverse mappings between category names and integer IDs."""
    label_to_idx = {name: idx for idx, name in enumerate(categories)}
    idx_to_label = {idx: name for name, idx in label_to_idx.items()}
    return label_to_idx, idx_to_label


class SyntheticProductImageDataset(Dataset):
    """Deterministic RGB image dataset with distinct visual motifs per product category."""

    def __init__(
        self,
        num_samples: int = 400,
        categories: Sequence[str] = DEFAULT_CATEGORIES,
        img_size: int = 64,
        seed: int = 42,
    ):
        self.categories = list(categories)
        self.label_to_idx, self.idx_to_label = build_label_map(self.categories)
        self.img_size = img_size

        rng = np.random.default_rng(seed)
        images = np.zeros((num_samples, 3, img_size, img_size), dtype=np.float32)
        labels = np.zeros(num_samples, dtype=np.int64)

        num_classes = len(self.categories)
        for i in range(num_samples):
            cls_idx = i % num_classes
            category = self.categories[cls_idx]
            labels[i] = cls_idx

            # Subtle background texture in [0.05, 0.25]
            img = rng.uniform(0.05, 0.25, size=(3, img_size, img_size)).astype(np.float32)
            jitter = float(rng.uniform(-0.05, 0.05))

            if category == "electronics":
                # Rectangular circuit/screen frame + sharp horizontal & vertical grid lines
                pad = img_size // 6
                img[:, pad : img_size - pad, pad : img_size - pad] = 0.20 + jitter
                img[1, pad : img_size - pad, pad : img_size - pad] += 0.45
                img[2, ::8, pad : img_size - pad] = 0.90
                img[2, pad : img_size - pad, ::8] = 0.90
            elif category == "food":
                # Warm circular/elliptical plate motif in red/green channels
                yy, xx = np.ogrid[:img_size, :img_size]
                cy, cx = img_size / 2.0, img_size / 2.0
                radius = img_size * 0.30
                mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius ** 2)
                img[0, mask] = np.clip(0.85 + jitter, 0.0, 1.0)
                img[1, mask] = np.clip(0.55 + jitter, 0.0, 1.0)
                img[2, mask] = 0.15
            elif category == "fashion":
                # Diagonal textile weave / striped pattern
                for r in range(img_size):
                    for c in range(img_size):
                        if ((r + c) // 6) % 2 == 0:
                            img[0, r, c] = np.clip(0.75 + jitter, 0.0, 1.0)
                            img[2, r, c] = np.clip(0.65 + jitter, 0.0, 1.0)
            else:
                # Household: split two-tone wall/floor geometry with central block
                split = int(img_size * 0.62)
                img[:, :split, :] = np.clip(0.55 + jitter, 0.0, 1.0)
                img[:, split:, :] = np.clip(0.32 + jitter, 0.0, 1.0)
                b0, b1 = img_size // 3, (2 * img_size) // 3
                img[0, b0:b1, b0:b1] = 0.80
                img[1, b0:b1, b0:b1] = 0.75
                img[2, b0:b1, b0:b1] = 0.65

            images[i] = np.clip(img, 0.0, 1.0)

        self.X = torch.from_numpy(images)
        self.y = torch.from_numpy(labels)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class ProductFolderDataset(Dataset):
    """Loads product images from <split_dir>/<category>/<image_file> into float32 CHW tensors in [0, 1]."""

    def __init__(
        self,
        split_dir: str | Path,
        categories: Sequence[str] = DEFAULT_CATEGORIES,
        img_size: int = 64,
    ):
        self.split_dir = Path(split_dir)
        self.categories = list(categories)
        self.label_to_idx, self.idx_to_label = build_label_map(self.categories)
        self.img_size = img_size
        self.samples: list[tuple[Path, int]] = []

        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        for category in self.categories:
            cat_dir = self.split_dir / category
            if not cat_dir.is_dir():
                continue
            for file_path in sorted(cat_dir.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS:
                    self.samples.append((file_path, self.label_to_idx[category]))

        if not self.samples:
            raise ValueError(f"No valid image files found under {self.split_dir}")

        self.y = torch.tensor([label for _, label in self.samples], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as pil_img:
            rgb_img = pil_img.convert("RGB").resize(
                (self.img_size, self.img_size), Image.Resampling.BILINEAR
            )
            arr_hwc = np.asarray(rgb_img, dtype=np.float32) / 255.0

        tensor_chw = torch.from_numpy(arr_hwc).permute(2, 0, 1).contiguous()
        return tensor_chw, torch.tensor(label, dtype=torch.long)


def summarize_dataset(name: str, dataset: Dataset, idx_to_label: dict[int, str]) -> dict[str, int]:
    """Prints total samples and per-category counts."""
    if hasattr(dataset, "y"):
        labels_list = [int(v) for v in dataset.y.tolist()]
    else:
        labels_list = [int(dataset[i][1].item()) for i in range(len(dataset))]

    counts = Counter(labels_list)
    print(f"[{name}] total={len(dataset)}")
    for idx in sorted(idx_to_label):
        print(f"  - {idx_to_label[idx]:12s} (id={idx}): {counts.get(idx, 0)} samples")
    return dict(counts)


def build_product_dataloaders(
    data_root: str | Path = "data/products",
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    img_size: int = 64,
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader, dict[str, int], dict[int, str], str]:
    """Loads train/val product image folders if available; otherwise builds synthetic splits."""
    root = Path(data_root)
    train_dir = root / "train"
    val_dir = root / "val"
    label_to_idx, idx_to_label = build_label_map(categories)

    if train_dir.exists() and val_dir.exists():
        train_ds: Dataset = ProductFolderDataset(train_dir, categories=categories, img_size=img_size)
        val_ds: Dataset = ProductFolderDataset(val_dir, categories=categories, img_size=img_size)
        source = f"disk_folder:{root}"
    else:
        train_ds = SyntheticProductImageDataset(
            num_samples=480, categories=categories, img_size=img_size, seed=42
        )
        val_ds = SyntheticProductImageDataset(
            num_samples=160, categories=categories, img_size=img_size, seed=108
        )
        source = "synthetic_product_fallback"

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, label_to_idx, idx_to_label, source


if __name__ == "__main__":
    train_loader, val_loader, label_to_idx, idx_to_label, source = build_product_dataloaders(
        img_size=64, batch_size=16
    )
    batch_x, batch_y = next(iter(train_loader))

    print("--- Day 99: AI Product Image Classifier Dataset ---")
    print(f"Source:     {source}")
    print(f"Label map:  {label_to_idx}\n")

    summarize_dataset("Train Split", train_loader.dataset, idx_to_label)
    summarize_dataset("Val Split", val_loader.dataset, idx_to_label)

    print("\nFirst train batch check:")
    print(f"  X shape: {tuple(batch_x.shape)}, dtype={batch_x.dtype}, range=[{batch_x.min():.2f}, {batch_x.max():.2f}]")
    print(f"  y shape: {tuple(batch_y.shape)}, dtype={batch_y.dtype}, sample_ids={batch_y[:6].tolist()}")