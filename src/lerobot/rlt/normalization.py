from __future__ import annotations

from dataclasses import dataclass

import torch

from lerobot.utils.constants import ACTION, OBS_STR


def _stat_tensor(stats: dict, key: str, stat_name: str, dim: int | None = None) -> torch.Tensor:
    if key not in stats:
        if dim is None:
            raise KeyError(f"Missing dataset stats for {key}")
        # TODO: Need checking! 某些本地数据集可能缺少 stats；这里退化为不归一化，便于 smoke test。
        return torch.zeros(dim) if stat_name == "mean" else torch.ones(dim)
    value = stats[key][stat_name]
    if isinstance(value, torch.Tensor):
        return value.detach().float().flatten()
    return torch.tensor(value, dtype=torch.float32).flatten()


@dataclass
class RLTActionStateNormalizer:
    action_mean: torch.Tensor
    action_std: torch.Tensor
    state_mean: torch.Tensor
    state_std: torch.Tensor
    eps: float = 1e-6

    @classmethod
    def from_dataset_stats(cls, stats: dict, *, action_dim: int | None = None, state_dim: int | None = None):
        action_mean = _stat_tensor(stats, ACTION, "mean", action_dim)
        action_std = _stat_tensor(stats, ACTION, "std", action_dim)
        state_key = f"{OBS_STR}.state"
        state_mean = _stat_tensor(stats, state_key, "mean", state_dim)
        state_std = _stat_tensor(stats, state_key, "std", state_dim)
        return cls(action_mean=action_mean, action_std=action_std, state_mean=state_mean, state_std=state_std)

    def to(self, device: torch.device | str) -> "RLTActionStateNormalizer":
        return RLTActionStateNormalizer(
            action_mean=self.action_mean.to(device),
            action_std=self.action_std.to(device),
            state_mean=self.state_mean.to(device),
            state_std=self.state_std.to(device),
            eps=self.eps,
        )

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        mean = self.state_mean.to(state.device)
        std = self.state_std.to(state.device)
        return (state.float() - mean) / (std + self.eps)

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        mean = self.action_mean.to(action.device)
        std = self.action_std.to(action.device)
        return (action.float() - mean) / (std + self.eps)

    def unnormalize_action(self, action_norm: torch.Tensor) -> torch.Tensor:
        mean = self.action_mean.to(action_norm.device)
        std = self.action_std.to(action_norm.device)
        return action_norm.float() * (std + self.eps) + mean

    def state_dict(self) -> dict[str, torch.Tensor | float]:
        return {
            "action_mean": self.action_mean.cpu(),
            "action_std": self.action_std.cpu(),
            "state_mean": self.state_mean.cpu(),
            "state_std": self.state_std.cpu(),
            "eps": self.eps,
        }

    @classmethod
    def load_state_dict(cls, state: dict) -> "RLTActionStateNormalizer":
        return cls(
            action_mean=state["action_mean"].float(),
            action_std=state["action_std"].float(),
            state_mean=state["state_mean"].float(),
            state_std=state["state_std"].float(),
            eps=float(state.get("eps", 1e-6)),
        )

