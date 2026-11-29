import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Modular CNN for image classification with configurable channels and input size."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        img_size: int = 32,
        channel_dims: tuple[int, ...] = (32, 64, 128),
        hidden_fc: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        if not channel_dims:
            raise ValueError("channel_dims must contain at least one channel width.")

        blocks: list[nn.Module] = []
        prev_c = in_channels
        spatial = img_size

        for out_c in channel_dims:
            blocks.append(nn.Conv2d(prev_c, out_c, kernel_size=3, stride=1, padding=1))
            blocks.append(nn.ReLU())
            blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))
            spatial = spatial // 2
            prev_c = out_c

        if spatial < 1:
            raise ValueError("Input image size is too small for the number of pooling layers.")

        self.features = nn.Sequential(*blocks)
        flattened_dim = prev_c * spatial * spatial

        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(flattened_dim, hidden_fc),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_fc, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SimpleCNN(
        in_channels=3,
        num_classes=10,
        img_size=32,
        channel_dims=(32, 64, 128),
        hidden_fc=128,
        dropout=0.2,
    ).to(device)

    batch_x = torch.randn((8, 3, 32, 32), dtype=torch.float32, device=device)

    with torch.no_grad():
        feat_map = model.features(batch_x)
        logits = model(batch_x)

    print("--- Day 95: SimpleCNN Architecture ---")
    print(f"Device:             {device}")
    print(f"Input batch shape:  {tuple(batch_x.shape)}")
    print(f"Feature map shape:  {tuple(feat_map.shape)}")
    print(f"Logits output shape:{tuple(logits.shape)}")
    print(f"Trainable params:   {count_params(model):,}")