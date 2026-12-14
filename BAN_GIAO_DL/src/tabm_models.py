"""Thin adapters around the official, commit-pinned TabM and ResNet sources."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deps"))
sys.path.insert(0, str(ROOT / "vendor" / "tabm"))
sys.path.insert(0, str(ROOT / "vendor" / "rtdl-revisiting-models" / "package"))

from tabm import TabM  # noqa: E402



class ModelAdapter(torch.nn.Module):
    def __init__(self, name: str, numeric_width: int, cardinalities: list[int], config: dict):
        super().__init__()
        self.name = name
        self.cardinalities = cardinalities
        if name == "TabM":
            self.model = TabM.make(n_num_features=numeric_width, cat_cardinalities=cardinalities,
                                   d_out=4, **config)
        elif name == "ResNet":
            self.model = ResNet(d_in=numeric_width + sum(cardinalities), d_out=4, **config)
        else:
            raise ValueError(f"Unknown DL model: {name}")

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        if self.name == "TabM":
            return self.model(x_num if x_num.shape[1] else None, x_cat if x_cat.shape[1] else None)
        one_hot = [F.one_hot(x_cat[:, i], cardinality).float()
                   for i, cardinality in enumerate(self.cardinalities)]
        x = torch.cat([x_num, *one_hot], dim=1)
        return self.model(x)

    def loss(self, logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor | None):
        if self.name == "TabM":
            if logits.ndim != 3 or logits.shape[2] != 4:
                raise ValueError(f"Wrong TabM logits shape: {tuple(logits.shape)}")
            return torch.stack([F.cross_entropy(logits[:, k, :], target, weight=weights)
                                for k in range(logits.shape[1])]).mean()
        if logits.ndim != 2 or logits.shape[1] != 4:
            raise ValueError(f"Wrong ResNet logits shape: {tuple(logits.shape)}")
        return F.cross_entropy(logits, target, weight=weights)

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        if self.name == "TabM":
            return logits.softmax(-1).mean(1)
        return logits.softmax(-1)


def class_weights(target: torch.Tensor, condition: str, device: torch.device):
    if condition == "S0":
        return None
    if condition != "S1":
        raise ValueError(f"Unknown imbalance condition: {condition}")
    counts = torch.bincount(target, minlength=4).float()
    if (counts == 0).any():
        raise ValueError("All four classes must occur in Train")
    return (len(target) / (4 * counts)).to(device)
