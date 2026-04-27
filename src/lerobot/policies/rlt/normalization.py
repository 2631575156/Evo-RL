#!/usr/bin/env python

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor


def _as_float_tensor(value: Any, *, device: torch.device | None = None) -> Tensor:
    return torch.as_tensor(value, dtype=torch.float32, device=device)


@dataclass
class ActionQuantileNormalizer:
    q01: Tensor
    q99: Tensor
    eps: float = 1e-6

    @classmethod
    def from_arrays(cls, q01: Any, q99: Any, eps: float = 1e-6) -> "ActionQuantileNormalizer":
        return cls(_as_float_tensor(q01), _as_float_tensor(q99), eps=float(eps))

    @classmethod
    def from_stats_json(cls, path: Path, eps: float = 1e-6) -> "ActionQuantileNormalizer":
        stats = json.loads(path.read_text(encoding="utf-8"))
        action_stats = stats.get("action", stats.get("observation.action", stats))
        q01 = action_stats.get("q01", action_stats.get("quantile_01"))
        q99 = action_stats.get("q99", action_stats.get("quantile_99"))
        if q01 is None or q99 is None:
            raise ValueError(f"Cannot find action q01/q99 in stats file: {path}")
        return cls.from_arrays(q01, q99, eps=eps)

    @classmethod
    def from_action_samples(cls, actions: np.ndarray | Tensor, eps: float = 1e-6) -> "ActionQuantileNormalizer":
        arr = np.asarray(actions, dtype=np.float32)
        flat = arr.reshape(-1, arr.shape[-1])
        return cls.from_arrays(np.quantile(flat, 0.01, axis=0), np.quantile(flat, 0.99, axis=0), eps=eps)

    @property
    def action_dim(self) -> int:
        return int(self.q01.numel())

    def to(self, device: torch.device | str) -> "ActionQuantileNormalizer":
        return ActionQuantileNormalizer(self.q01.to(device), self.q99.to(device), self.eps)

    def normalize(self, action: Tensor) -> Tensor:
        q01 = self.q01.to(action.device)
        q99 = self.q99.to(action.device)
        norm = 2.0 * (action - q01) / (q99 - q01 + self.eps) - 1.0
        return torch.clamp(norm, -1.0, 1.0)

    def inverse(self, action_norm: Tensor) -> Tensor:
        q01 = self.q01.to(action_norm.device)
        q99 = self.q99.to(action_norm.device)
        return (action_norm + 1.0) * 0.5 * (q99 - q01 + self.eps) + q01

    def state_dict(self) -> dict[str, Any]:
        return {"q01": self.q01.cpu().tolist(), "q99": self.q99.cpu().tolist(), "eps": self.eps}

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.state_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "ActionQuantileNormalizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_arrays(data["q01"], data["q99"], eps=float(data.get("eps", 1e-6)))


def clip_physical_action_delta(action: Tensor, previous_action: Tensor | None, max_delta: float | None) -> Tensor:
    if previous_action is None or max_delta is None or max_delta <= 0:
        return action
    # 真机单步限幅策略需与 ARX5 运行脚本继续对齐。
    # TODO: Need checking!
    return previous_action + torch.clamp(action - previous_action, -float(max_delta), float(max_delta))
