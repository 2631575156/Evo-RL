from __future__ import annotations

import copy

import torch
from torch import nn

from lerobot.rlt.configuration_rlt import RLTPolicyConfig


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, hidden_layers: int):
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(in_dim)]
        last_dim = in_dim
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(last_dim, hidden_dim), nn.SiLU()])
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RLTActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, cfg: RLTPolicyConfig):
        super().__init__()
        self.action_dim = action_dim
        self.std = float(cfg.actor_fixed_std)
        self.net = MLP(state_dim + action_dim, action_dim, cfg.hidden_dim, cfg.actor_hidden_layers)

    def mean(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, ref], dim=-1))

    def sample(self, x: torch.Tensor, ref: torch.Tensor, *, deterministic: bool, clip: float) -> torch.Tensor:
        mu = self.mean(x, ref)
        if deterministic:
            action = mu
        else:
            action = mu + self.std * torch.randn_like(mu)
        return action.clamp(-clip, clip)


class TwinQCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, cfg: RLTPolicyConfig):
        super().__init__()
        self.q1 = MLP(state_dim + action_dim, 1, cfg.hidden_dim, cfg.critic_hidden_layers)
        self.q2 = MLP(state_dim + action_dim, 1, cfg.hidden_dim, cfg.critic_hidden_layers)

    def forward(self, x: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, action], dim=-1)
        return self.q1(xa).squeeze(-1), self.q2(xa).squeeze(-1)


def make_target(module: nn.Module) -> nn.Module:
    target = copy.deepcopy(module)
    for param in target.parameters():
        param.requires_grad = False
    return target


@torch.no_grad()
def polyak_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    for src_param, tgt_param in zip(source.parameters(), target.parameters(), strict=True):
        tgt_param.data.mul_(1.0 - tau).add_(src_param.data, alpha=tau)

