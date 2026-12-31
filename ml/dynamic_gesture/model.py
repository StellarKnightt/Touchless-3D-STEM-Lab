"""PyTorch sequence models for dynamic hand gesture recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


class DynamicGestureBiGRU(nn.Module):
    """Bidirectional GRU for (B, T, F) landmark sequence classification."""

    def __init__(self, input_dim: int = 66, hidden_dim: int = 64, num_classes: int = 7, dropout: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        # Global mean + max pooling over time is robust to timing shifts
        pooled = out.mean(dim=1)
        return self.head(pooled)


class DynamicGestureCNN1D(nn.Module):
    """Lightweight 1D-CNN for (B, T, F) temporal gesture classification."""

    def __init__(self, input_dim: int = 66, num_classes: int = 7, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, F) -> (B, F, T)
        return self.head(self.net(x.transpose(1, 2)))

