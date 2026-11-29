import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from day_95_cnn_architecture import SimpleCNN


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SyntheticPatternImageDataset(Dataset):
    """Generates reproducible 3x32x32 image tensors with class-specific visual structure."""

    def __init__(
        self,
        num_samples: int = 600,
        num_classes: int = 4,
        img_size: int = 32,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        images = np.zeros((num_samples, 3, img_size, img_size), dtype=np.float32)
        labels = np.zeros(num_samples, dtype=np.int64)

        for i in range(num_samples):
            cls = int(i % num_classes)
            labels[i] = cls

            # Base mild background noise
            img = rng.normal(0.0, 0.15, size=(3, img_size, img_size)).astype(np.float32)

            if cls == 0:
                # Bright horizontal band across middle rows
                img[0, 12:20, :] += 1.4
            elif cls == 1:
                # Bright vertical band across middle columns
                img[1, :, 12:20] += 1.4
            elif cls == 2:
                # Central square block
                img[2, 10:22, 10:22] += 1.5
            else:
                # Diagonal stripe pattern
                for idx in range(img_size):
                    img[0, idx, idx] += 1.4
                    img[1, idx, (idx + 1) % img_size] += 1.0

            images[i] = img

        self.X = torch.from_numpy(images)
        self.y = torch.from_numpy(labels)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        batch_size = batch_x.shape[0]

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            pred_classes = logits.argmax(dim=1)
            correct += int((pred_classes == batch_y).sum().item())
            loss_sum += loss.item() * batch_size
            total += batch_size

    return loss_sum / total, correct / total


def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_size = batch_x.shape[0]

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            pred_classes = logits.argmax(dim=1)
            correct += int((pred_classes == batch_y).sum().item())
            loss_sum += loss.item() * batch_size
            total += batch_size

    return loss_sum / total, correct / total


if __name__ == "__main__":
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_classes = 4
    img_size = 32

    train_ds = SyntheticPatternImageDataset(num_samples=600, num_classes=num_classes, img_size=img_size, seed=42)
    val_ds = SyntheticPatternImageDataset(num_samples=200, num_classes=num_classes, img_size=img_size, seed=99)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    model = SimpleCNN(
        in_channels=3,
        num_classes=num_classes,
        img_size=img_size,
        channel_dims=(16, 32, 64),
        hidden_fc=64,
        dropout=0.1,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)

    epochs = 12
    print("--- Day 96: CNN Image Classifier ---")
    print(f"Device: {device} | Classes: {num_classes} | Train: {len(train_ds)} | Val: {len(val_ds)}\n")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = eval_epoch(model, val_loader, criterion, device)

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:2d}/{epochs:2d} | "
                f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc * 100:6.2f}% | "
                f"Val Loss: {va_loss:.4f} | Val Acc: {va_acc * 100:6.2f}%"
            )