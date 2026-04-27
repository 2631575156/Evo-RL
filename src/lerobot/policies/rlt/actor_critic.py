#!/usr/bin/env python

from __future__ import annotations

import torch
from torch import Tensor, nn


def mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for hidden_dim in hidden_dims:
        layers.extend([nn.Linear(last, hidden_dim), nn.SiLU()])
        last = hidden_dim
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class RLTActor(nn.Module):
    def __init__(self, x_dim: int, chunk_dim: int, hidden_dims: tuple[int, ...], std: float = 0.05) -> None:
        super().__init__()
        self.net = mlp(x_dim + chunk_dim, hidden_dims, chunk_dim)
        self.std = float(std)

    def mean(self, x: Tensor, ref: Tensor) -> Tensor:
        return torch.tanh(self.net(torch.cat([x, ref], dim=-1)))

    def sample(self, x: Tensor, ref: Tensor, deterministic: bool = False) -> Tensor:
        mu = self.mean(x, ref)
        if deterministic:
            return mu
        noise = torch.randn_like(mu) * self.std
        return torch.clamp(mu + noise, -1.0, 1.0)


class RLTCritic(nn.Module):
    def __init__(self, x_dim: int, chunk_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        self.net = mlp(x_dim + chunk_dim, hidden_dims, 1)

    def forward(self, x: Tensor, action_chunk: Tensor) -> Tensor:
        return self.net(torch.cat([x, action_chunk], dim=-1)).squeeze(-1)


class RLTTwinCritic(nn.Module):
    def __init__(self, x_dim: int, chunk_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        self.q1 = RLTCritic(x_dim, chunk_dim, hidden_dims)
        self.q2 = RLTCritic(x_dim, chunk_dim, hidden_dims)

    def forward(self, x: Tensor, action_chunk: Tensor) -> tuple[Tensor, Tensor]:
        return self.q1(x, action_chunk), self.q2(x, action_chunk)
