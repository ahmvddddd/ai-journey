from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from day_100_preprocessing import build_preprocessed_dataloaders
from day_101_model import ProductClassifierCNN, count_model_parameters
from day_99_dataset import DEFAULT_CATEGORIES


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Runs one training epoch (when optimizer is provided) or one evaluation epoch."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    loss_sum = 0.0
    correct = 0
    total = 0

    grad_context = torch.enable_grad() if is_train else torch.no_grad()
    with grad_context:
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device, dtype=torch.long)
            batch_size = batch_x.shape[0]

            if is_train and optimizer is not None:
                optimizer.zero_grad()

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            if is_train and optimizer is not None:
                loss.backward()
                optimizer.step()

            preds = logits.argmax(dim=1)
            correct += int((preds == batch_y).sum().item())
            loss_sum += float(loss.item()) * batch_size
            total += batch_size

    mean_loss = loss_sum / max(total, 1)
    accuracy = correct / max(total, 1)
    return mean_loss, accuracy


def train_product_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    label_to_idx: dict[str, int],
    idx_to_label: dict[int, str],
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    img_size: int = 64,
    channel_dims: tuple[int, ...] = (32, 64, 128),
    dropout: float = 0.25,
    epochs: int = 15,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    checkpoint_path: str | Path = "artifacts/product_classifier_best.pt",
) -> tuple[list[dict[str, float]], Path]:
    """Trains the product classifier, updates LR on validation plateaus, and saves best weights."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    ckpt_file = Path(checkpoint_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step(va_loss)

        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append({
            "epoch": float(epoch),
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": va_loss,
            "val_acc": va_acc,
            "lr": current_lr,
        })

        # Prefer higher validation accuracy; break ties with lower validation loss
        is_better = (va_acc > best_val_acc) or (
            np.isclose(va_acc, best_val_acc) and va_loss < best_val_loss
        )
        if is_better:
            best_val_acc = va_acc
            best_val_loss = va_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "label_to_idx": label_to_idx,
                    "idx_to_label": idx_to_label,
                    "mean": mean,
                    "std": std,
                    "img_size": img_size,
                    "channel_dims": channel_dims,
                    "dropout": dropout,
                    "val_loss": va_loss,
                    "val_acc": va_acc,
                },
                ckpt_file,
            )

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:2d}/{epochs:2d} | "
                f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc * 100:6.2f}% | "
                f"Val Loss: {va_loss:.4f} | Val Acc: {va_acc * 100:6.2f}% | "
                f"LR: {current_lr:.6f}"
            )

    return history, ckpt_file


def main(
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    img_size: int = 64,
    batch_size: int = 32,
    epochs: int = 15,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[list[dict[str, float]], Path]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, label_to_idx, idx_to_label, mean, std, source = build_preprocessed_dataloaders(
        categories=categories,
        img_size=img_size,
        batch_size=batch_size,
        use_dataset_stats=True,
        seed=seed,
    )

    channel_dims = (32, 64, 128)
    dropout = 0.25

    model = ProductClassifierCNN(
        in_channels=3,
        num_classes=len(label_to_idx),
        channel_dims=channel_dims,
        dropout=dropout,
    ).to(device)

    total_params, trainable_params = count_model_parameters(model)

    print("--- Day 102: Product Image Classifier Training ---")
    print(f"Data source:      {source}")
    print(f"Device:           {device}")
    print(f"Trainable params: {trainable_params:,} / {total_params:,}")
    print(f"Categories:       {list(label_to_idx.keys())}\n")

    history, ckpt_file = train_product_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        label_to_idx=label_to_idx,
        idx_to_label=idx_to_label,
        mean=mean,
        std=std,
        img_size=img_size,
        channel_dims=channel_dims,
        dropout=dropout,
        epochs=epochs,
        lr=lr,
    )

    best_entry = max(history, key=lambda r: (r["val_acc"], -r["val_loss"]))
    print("\n--- Training Complete ---")
    print(f"Best Val Acc:     {best_entry['val_acc'] * 100:.2f}% at epoch {int(best_entry['epoch'])}")
    print(f"Best Val Loss:    {best_entry['val_loss']:.4f}")
    print(f"Checkpoint saved: {ckpt_file}")
    return history, ckpt_file


if __name__ == "__main__":
    main()