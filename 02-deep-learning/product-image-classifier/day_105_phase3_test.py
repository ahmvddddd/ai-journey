import io
import time
from typing import Callable

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from day_100_preprocessing import build_preprocessed_dataloaders, preprocess_pil_image
from day_101_model import ProductClassifierCNN, count_model_parameters
from day_102_training import main as run_training_main
from day_103_evaluation import (
    build_confusion_matrix,
    collect_predictions_and_loss,
    compute_classification_report,
    load_classifier_from_checkpoint,
)
from day_104_api_prototype import ProductClassifierService
from day_99_dataset import DEFAULT_CATEGORIES


def test_dataset_and_preprocessing(
    img_size: int = 64,
    batch_size: int = 16,
) -> dict[str, object]:
    train_loader, val_loader, label_to_idx, idx_to_label, mean, std, source = build_preprocessed_dataloaders(
        categories=DEFAULT_CATEGORIES,
        img_size=img_size,
        batch_size=batch_size,
        use_dataset_stats=True,
        seed=42,
    )

    assert len(train_loader.dataset) > 0, "Training dataset must not be empty."
    assert len(val_loader.dataset) > 0, "Validation dataset must not be empty."
    assert len(label_to_idx) == len(DEFAULT_CATEGORIES), "Unexpected category count."
    assert len(mean) == 3 and len(std) == 3, "RGB mean and std must each have 3 channels."

    batch_x, batch_y = next(iter(train_loader))
    assert batch_x.shape == (batch_size, 3, img_size, img_size), f"Unexpected batch_x shape: {batch_x.shape}"
    assert batch_y.shape == (batch_size,), f"Unexpected batch_y shape: {batch_y.shape}"
    assert batch_x.dtype == torch.float32, f"Expected float32 batch_x, got {batch_x.dtype}"
    assert batch_y.dtype == torch.int64, f"Expected int64 batch_y, got {batch_y.dtype}"
    assert torch.isfinite(batch_x).all(), "batch_x contains NaN or Inf values."
    assert ((batch_y >= 0) & (batch_y < len(label_to_idx))).all(), "Target label ID out of bounds."

    pil_sample = Image.fromarray(np.full((96, 128, 3), 120, dtype=np.uint8), mode="RGB")
    single_chw = preprocess_pil_image(pil_sample, img_size=img_size, mean=mean, std=std)
    assert single_chw.shape == (3, img_size, img_size), f"Unexpected single_chw shape: {single_chw.shape}"
    assert torch.isfinite(single_chw).all(), "single_chw contains non-finite values."

    return {
        "source": source,
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "idx_to_label": idx_to_label,
    }


def test_model_forward_and_backward(
    num_classes: int = len(DEFAULT_CATEGORIES),
    img_size: int = 64,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ProductClassifierCNN(
        in_channels=3,
        num_classes=num_classes,
        channel_dims=(32, 64, 128),
        dropout=0.25,
    ).to(device)

    x = torch.randn((4, 3, img_size, img_size), dtype=torch.float32, device=device)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=device)

    criterion = nn.CrossEntropyLoss()
    logits = model(x)
    assert logits.shape == (4, num_classes), f"Expected logits shape (4, {num_classes}), got {logits.shape}"
    assert torch.isfinite(logits).all(), "Model logits contain NaN or Inf."

    loss = criterion(logits, y)
    assert torch.isfinite(loss), "CrossEntropyLoss is non-finite."

    model.zero_grad()
    loss.backward()

    grad_count = 0
    for param in model.parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), "Non-finite gradient detected."
            grad_count += 1

    assert grad_count > 0, "No parameter gradients were populated after backward()."
    total_params, trainable_params = count_model_parameters(model)
    return {
        "device": str(device),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "sample_loss": round(float(loss.item()), 4),
    }


def test_checkpoint_and_evaluation(
    checkpoint_path: str = "artifacts/product_classifier_best.pt",
) -> dict[str, object]:
    run_training_main(epochs=6, batch_size=32, seed=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, label_to_idx, idx_to_label, mean, std, img_size, _ = load_classifier_from_checkpoint(
        checkpoint_path, device=device
    )

    _, val_loader, _, _, _, _, _ = build_preprocessed_dataloaders(
        categories=list(label_to_idx.keys()),
        img_size=img_size,
        batch_size=32,
        use_dataset_stats=False,
        seed=42,
    )
    val_loader.dataset.mean = mean
    val_loader.dataset.std = std

    criterion = nn.CrossEntropyLoss()
    val_loss, y_true, y_pred = collect_predictions_and_loss(model, val_loader, criterion, device)
    cm = build_confusion_matrix(y_true, y_pred, num_classes=len(label_to_idx))
    report = compute_classification_report(cm, idx_to_label=idx_to_label)

    assert cm.shape == (len(label_to_idx), len(label_to_idx)), "Confusion matrix shape mismatch."
    assert int(cm.sum()) == len(val_loader.dataset), "Confusion matrix total does not match val size."
    assert 0.0 <= report["overall_accuracy"] <= 1.0, "Overall accuracy out of [0, 1]."
    assert 0.0 <= report["macro_f1"] <= 1.0, "Macro F1 out of [0, 1]."

    return {
        "val_loss": round(float(val_loss), 4),
        "val_acc": round(float(report["overall_accuracy"]) * 100.0, 2),
        "macro_f1": round(float(report["macro_f1"]) * 100.0, 2),
    }


def test_service_inference_and_validation(
    checkpoint_path: str = "artifacts/product_classifier_best.pt",
) -> dict[str, object]:
    service = ProductClassifierService(checkpoint_path=checkpoint_path)
    health = service.health_status()
    assert health["status"] == "ok", f"Unexpected health status: {health}"
    assert set(health["categories"]) == set(DEFAULT_CATEGORIES), "Category list mismatch in health check."

    img = Image.new("RGB", (service.img_size, service.img_size), color=(180, 90, 45))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    valid_bytes = buf.getvalue()

    pred = service.predict_bytes(valid_bytes, top_k=4)
    assert pred["predicted_category"] in DEFAULT_CATEGORIES, f"Invalid predicted category: {pred}"
    assert 0.0 <= pred["confidence"] <= 1.0, f"Confidence out of range: {pred}"
    assert len(pred["predictions"]) == len(DEFAULT_CATEGORIES), "Expected full top-4 breakdown."

    prob_sum = sum(float(item["confidence"]) for item in pred["predictions"])
    assert abs(prob_sum - 1.0) < 0.05, f"Probabilities should sum near 1.0, got {prob_sum}"

    # Verify invalid / empty payloads raise ValueError cleanly
    invalid_caught = 0
    for bad_payload in (b"", b"not-an-image-payload"):
        try:
            service.predict_bytes(bad_payload)
            raise AssertionError("Expected ValueError for invalid image bytes.")
        except ValueError:
            invalid_caught += 1

    assert invalid_caught == 2, "Both invalid payloads must raise ValueError."

    return {
        "predicted_category": pred["predicted_category"],
        "confidence": pred["confidence"],
        "invalid_inputs_rejected": invalid_caught,
    }


def run_phase3_tests() -> bool:
    checks: list[tuple[str, Callable[[], dict[str, object]]]] = [
        ("1. Dataset & Preprocessing", test_dataset_and_preprocessing),
        ("2. Model Forward & Backward", test_model_forward_and_backward),
        ("3. Checkpoint & Evaluation", test_checkpoint_and_evaluation),
        ("4. Service Inference & Validation", test_service_inference_and_validation),
    ]

    print("=== Day 105: Week 15 / Phase 3 End-to-End Verification ===")
    all_passed = True

    for name, fn in checks:
        t0 = time.perf_counter()
        try:
            details = fn()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[PASS] {name:34s} ({elapsed_ms:6.1f} ms) -> {details}")
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            all_passed = False
            print(f"[FAIL] {name:34s} ({elapsed_ms:6.1f} ms) -> {type(exc).__name__}: {exc}")

    print("=" * 60)
    print(f"Phase 3 Suite Result: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    return all_passed


if __name__ == "__main__":
    passed = run_phase3_tests()
    if not passed:
        raise SystemExit(1)