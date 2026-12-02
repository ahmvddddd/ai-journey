from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from day_100_preprocessing import DEFAULT_RGB_MEAN, DEFAULT_RGB_STD, build_preprocessed_dataloaders
from day_101_model import ProductClassifierCNN
from day_102_training import main as run_training_main
from day_99_dataset import DEFAULT_CATEGORIES


def load_classifier_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, int], dict[int, str], tuple[float, float, float], tuple[float, float, float], int, dict[str, Any]]:
    """Loads model weights and preprocessing/label metadata from a saved .pt checkpoint."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_file}. Run Day 102 training first.")

    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)

    label_to_idx: dict[str, int] = dict(ckpt.get("label_to_idx", {c: i for i, c in enumerate(DEFAULT_CATEGORIES)}))
    raw_idx_to_label = ckpt.get("idx_to_label", {i: c for c, i in label_to_idx.items()})
    idx_to_label: dict[int, str] = {int(k): str(v) for k, v in raw_idx_to_label.items()}

    mean = tuple(float(v) for v in ckpt.get("mean", DEFAULT_RGB_MEAN))
    std = tuple(float(v) for v in ckpt.get("std", DEFAULT_RGB_STD))
    img_size = int(ckpt.get("img_size", 64))
    channel_dims = tuple(int(c) for c in ckpt.get("channel_dims", (32, 64, 128)))
    dropout = float(ckpt.get("dropout", 0.25))

    model = ProductClassifierCNN(
        in_channels=3,
        num_classes=len(label_to_idx),
        channel_dims=channel_dims,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, label_to_idx, idx_to_label, mean, std, img_size, ckpt


@torch.no_grad()
def collect_predictions_and_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Runs evaluation over a DataLoader and returns (mean_loss, y_true, y_pred)."""
    model.eval()
    loss_sum = 0.0
    total = 0
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device, dtype=torch.long)
        batch_size = batch_x.shape[0]

        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        preds = logits.argmax(dim=1)

        loss_sum += float(loss.item()) * batch_size
        total += batch_size

        y_true_parts.append(batch_y.cpu().numpy())
        y_pred_parts.append(preds.cpu().numpy())

    mean_loss = loss_sum / max(total, 1)
    y_true = np.concatenate(y_true_parts) if y_true_parts else np.array([], dtype=np.int64)
    y_pred = np.concatenate(y_pred_parts) if y_pred_parts else np.array([], dtype=np.int64)
    return mean_loss, y_true, y_pred


def build_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Builds a KxK confusion matrix where rows=true class and columns=predicted class."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_classification_report(cm: np.ndarray, idx_to_label: dict[int, str]) -> dict[str, Any]:
    """Computes per-class precision, recall, F1, support, accuracy, and macro averages."""
    num_classes = cm.shape[0]
    total_samples = int(cm.sum())
    correct_samples = int(np.trace(cm))
    overall_acc = correct_samples / total_samples if total_samples > 0 else 0.0

    per_class: list[dict[str, Any]] = []
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []

    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

        per_class.append({
            "class_id": c,
            "category": idx_to_label.get(c, str(c)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })

    return {
        "overall_accuracy": overall_acc,
        "macro_precision": float(np.mean(precisions)) if precisions else 0.0,
        "macro_recall": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "total_samples": total_samples,
        "per_class": per_class,
    }


def print_evaluation_summary(
    mean_loss: float,
    cm: np.ndarray,
    report: dict[str, Any],
    idx_to_label: dict[int, str],
) -> None:
    """Formats overall metrics, per-class scores, and confusion matrix for terminal/notebook logs."""
    num_classes = cm.shape[0]
    labels = [idx_to_label[i] for i in range(num_classes)]

    print("--- Day 103: Product Image Classifier Evaluation ---")
    print(f"Samples evaluated: {report['total_samples']}")
    print(f"Val CrossEntropy:  {mean_loss:.4f}")
    print(f"Overall Accuracy:  {report['overall_accuracy'] * 100:.2f}%")
    print(f"Macro Precision:   {report['macro_precision'] * 100:.2f}%")
    print(f"Macro Recall:      {report['macro_recall'] * 100:.2f}%")
    print(f"Macro F1-Score:    {report['macro_f1'] * 100:.2f}%\n")

    print("Per-Class Breakdown:")
    print(f"  {'Category':12s} | {'Precision':9s} | {'Recall':9s} | {'F1-Score':9s} | {'Support':7s}")
    print(f"  {'-'*12}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*7}")
    for row in report["per_class"]:
        print(
            f"  {row['category']:12s} | "
            f"{row['precision'] * 100:8.2f}% | "
            f"{row['recall'] * 100:8.2f}% | "
            f"{row['f1'] * 100:8.2f}% | "
            f"{row['support']:7d}"
        )

    header = "True \\ Pred | " + " | ".join(f"{name:11s}" for name in labels)
    print(f"\nConfusion Matrix (rows=true, cols=predicted):\n  {header}")
    print("  " + "-" * len(header))
    for r in range(num_classes):
        vals = " | ".join(f"{int(cm[r, c]):11d}" for c in range(num_classes))
        print(f"  {labels[r]:11s} | {vals}")


def main(checkpoint_path: str | Path = "artifacts/product_classifier_best.pt") -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_file = Path(checkpoint_path)

    if not ckpt_file.exists():
        run_training_main()

    model, label_to_idx, idx_to_label, mean, std, img_size, _ = load_classifier_from_checkpoint(
        ckpt_file, device=device
    )

    _, val_loader, _, _, _, _, source = build_preprocessed_dataloaders(
        categories=list(label_to_idx.keys()),
        img_size=img_size,
        batch_size=32,
        use_dataset_stats=False,
        seed=42,
    )

    # Ensure validation loader uses the exact mean and std stored in the checkpoint
    val_loader.dataset.mean = mean
    val_loader.dataset.std = std

    criterion = nn.CrossEntropyLoss()
    mean_loss, y_true, y_pred = collect_predictions_and_loss(model, val_loader, criterion, device)
    cm = build_confusion_matrix(y_true, y_pred, num_classes=len(label_to_idx))
    report = compute_classification_report(cm, idx_to_label=idx_to_label)

    print(f"Data source: {source} | Device: {device}")
    print_evaluation_summary(mean_loss, cm, report, idx_to_label)

    return {
        "loss": mean_loss,
        "confusion_matrix": cm,
        "report": report,
    }


if __name__ == "__main__":
    main()