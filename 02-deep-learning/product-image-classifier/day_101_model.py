from typing import Sequence

import torch
import torch.nn as nn

from day_100_preprocessing import build_preprocessed_dataloaders
from day_99_dataset import DEFAULT_CATEGORIES


class ProductClassifierCNN(nn.Module):
    """Convolutional neural network for multi-class product image classification."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = len(DEFAULT_CATEGORIES),
        channel_dims: tuple[int, ...] = (32, 64, 128),
        dropout: float = 0.25,
    ):
        super().__init__()
        if not channel_dims:
            raise ValueError("channel_dims must include at least one convolutional stage.")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2 for classification.")

        layers: list[nn.Module] = []
        prev_c = in_channels

        for out_c in channel_dims:
            layers.extend([
                nn.Conv2d(prev_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ])
            prev_c = out_c

        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(p=dropout),
            nn.Linear(prev_c, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw unnormalized class logits of shape (batch_size, num_classes)."""
        feat_maps = self.backbone(x)
        pooled = self.pool(feat_maps)
        return self.head(pooled)

    @torch.no_grad()
    def predict_top_k(
        self,
        x: torch.Tensor,
        idx_to_label: dict[int, str],
        k: int = 2,
    ) -> list[list[dict[str, float | int | str]]]:
        """Runs inference and returns top-k category predictions per sample in batch x."""
        self.eval()
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        top_k = min(k, logits.shape[1])
        top_probs, top_indices = torch.topk(probs, k=top_k, dim=1)

        batch_results: list[list[dict[str, float | int | str]]] = []
        for row_probs, row_indices in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist()):
            sample_preds = [
                {
                    "class_id": int(cls_id),
                    "category": idx_to_label[int(cls_id)],
                    "probability": round(float(prob), 4),
                }
                for prob, cls_id in zip(row_probs, row_indices)
            ]
            batch_results.append(sample_preds)

        return batch_results


def count_model_parameters(model: nn.Module) -> tuple[int, int]:
    """Returns (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, _, label_to_idx, idx_to_label, _, _, source = build_preprocessed_dataloaders(
        categories=DEFAULT_CATEGORIES,
        img_size=64,
        batch_size=16,
        use_dataset_stats=True,
        seed=42,
    )

    model = ProductClassifierCNN(
        in_channels=3,
        num_classes=len(label_to_idx),
        channel_dims=(32, 64, 128),
        dropout=0.25,
    ).to(device)

    batch_x, batch_y = next(iter(train_loader))
    batch_x = batch_x.to(device)

    with torch.no_grad():
        backbone_out = model.backbone(batch_x)
        pooled_out = model.pool(backbone_out)
        logits = model(batch_x)

    total_params, trainable_params = count_model_parameters(model)
    top_preds = model.predict_top_k(batch_x[:2], idx_to_label=idx_to_label, k=2)

    print("--- Day 101: ProductClassifierCNN Architecture ---")
    print(f"Source:           {source}")
    print(f"Device:           {device}")
    print(f"Categories:       {label_to_idx}")
    print(f"Total params:     {total_params:,} (trainable: {trainable_params:,})")
    print(f"Input X shape:    {tuple(batch_x.shape)}")
    print(f"Backbone shape:   {tuple(backbone_out.shape)}")
    print(f"Pooled shape:     {tuple(pooled_out.shape)}")
    print(f"Logits shape:     {tuple(logits.shape)}")
    print(f"Targets y shape:  {tuple(batch_y.shape)}\n")

    for i, sample in enumerate(top_preds):
        true_name = idx_to_label[int(batch_y[i].item())]
        print(f"Sample {i} (true={true_name}): {sample}")