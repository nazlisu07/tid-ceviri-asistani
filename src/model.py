"""Eklem noktası dizilerinden işaret sınıflandıran GRU modeli."""

from __future__ import annotations

import torch
from torch import nn


class SignClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden: int = 128, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.proj = nn.Sequential(nn.Linear(input_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0)
        self.attn = nn.Linear(2 * hidden, 1)  # zamansal dikkat havuzlama
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, D)
        h, _ = self.gru(self.proj(self.input_norm(x)))
        w = torch.softmax(self.attn(h), dim=1)            # (B, T, 1)
        return self.head((w * h).sum(dim=1))


def save(model: SignClassifier, labels: list[str], path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "labels": labels,
                "input_dim": model.input_norm.normalized_shape[0]}, path)


def load(path, device: str = "cpu") -> tuple[SignClassifier, list[str]]:
    ckpt = torch.load(path, map_location=device)
    model = SignClassifier(ckpt["input_dim"], len(ckpt["labels"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval().to(device), ckpt["labels"]
