#!/usr/bin/env python

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.policies.rlt.chunk_dataset import transition_dicts_to_batch
from lerobot.policies.rlt.configuration_rlt import RLTActorCriticConfig
from lerobot.policies.rlt.rlt_types import RLTTransition

REPLAY_FORMAT = "rlt_replay_v1"


class RLTReplayBuffer:
    FIELDS = (
        "x",
        "action_chunk",
        "reference_chunk",
        "reward_chunk",
        "done",
        "next_x",
        "next_reference_chunk",
        "is_intervention",
        "episode_index",
        "start_step",
    )

    def __init__(self, capacity: int = 200000) -> None:
        self.capacity = int(capacity)
        self._items: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._items)

    def append(self, item: dict[str, Any]) -> None:
        for field in self.FIELDS:
            if field not in item:
                raise KeyError(f"Missing replay field: {field}")
        self._items.append(item)
        if len(self._items) > self.capacity:
            del self._items[: len(self._items) - self.capacity]

    def extend(self, items: list[dict[str, Any]]) -> None:
        for item in items:
            self.append(item)

    def sample(self, batch_size: int, *, device: torch.device | str = "cpu") -> RLTTransition:
        if len(self._items) < batch_size:
            raise RuntimeError(f"Replay size {len(self._items)} < batch_size {batch_size}")
        idx = np.random.randint(0, len(self._items), size=int(batch_size))
        return transition_dicts_to_batch([self._items[int(i)] for i in idx], device=device)

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        if not self._items:
            return {field: np.asarray([]) for field in self.FIELDS}
        arrays: dict[str, np.ndarray] = {}
        for field in self.FIELDS:
            arrays[field] = np.asarray([item[field] for item in self._items])
        return arrays

    @classmethod
    def from_npz_dict(cls, arrays: dict[str, np.ndarray], capacity: int = 200000) -> "RLTReplayBuffer":
        buffer = cls(capacity=capacity)
        if "x" not in arrays or arrays["x"].size == 0:
            return buffer
        num_items = int(len(arrays["x"]))
        for idx in range(num_items):
            buffer.append({field: arrays[field][idx] for field in cls.FIELDS})
        return buffer

    def save(self, root: Path, *, meta: dict[str, Any] | None = None) -> None:
        root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(root / "transitions.npz", **self.to_npz_dict())
        replay_meta = {"format": REPLAY_FORMAT, "size": len(self), "capacity": self.capacity}
        if meta is not None:
            replay_meta.update(meta)
        (root / "meta.json").write_text(json.dumps(replay_meta, indent=2) + "\n", encoding="utf-8")
        with (root / "index.jsonl").open("w", encoding="utf-8") as f:
            for idx, item in enumerate(self._items):
                f.write(
                    json.dumps(
                        {
                            "index": idx,
                            "episode_index": int(item["episode_index"]),
                            "start_step": int(item["start_step"]),
                            "done": bool(item["done"]),
                            "is_intervention": bool(item["is_intervention"]),
                        }
                    )
                    + "\n"
                )

    @classmethod
    def load(cls, root: Path, capacity: int | None = None) -> "RLTReplayBuffer":
        meta_path = root / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format") != REPLAY_FORMAT:
            raise ValueError(f"Unexpected replay format: {meta.get('format')!r}")
        resolved_capacity = int(capacity if capacity is not None else meta.get("capacity", 200000))
        arrays = dict(np.load(root / "transitions.npz", allow_pickle=False))
        return cls.from_npz_dict(arrays, capacity=resolved_capacity)


def default_replay_meta(cfg: RLTActorCriticConfig, *, stride: int = 2) -> dict[str, Any]:
    chunk_dim = cfg.chunk_length * cfg.action_dim
    return {
        "format": REPLAY_FORMAT,
        "action_dim": cfg.action_dim,
        "proprio_dim": cfg.proprio_dim,
        "rl_token_dim": cfg.rl_token_dim,
        "x_dim": cfg.rl_token_dim + cfg.proprio_dim,
        "chunk_length": cfg.chunk_length,
        "chunk_dim": chunk_dim,
        "stride": stride,
        "gamma": cfg.gamma,
        "action_space": "normalized_quantile_minus1_plus1",
        "whole_episode_is_critical": True,
    }
