#!/usr/bin/env python

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lerobot.policies.rlt.rlt_types import RLTTransition


def make_chunk_starts(num_steps: int, chunk_length: int = 10, stride: int = 2) -> list[int]:
    if num_steps < chunk_length:
        return []
    starts = list(range(0, num_steps - chunk_length + 1, stride))
    last_start = num_steps - chunk_length
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def episode_success_to_float(label_or_int: Any) -> float:
    if label_or_int in (1, "1", "success", True):
        return 1.0
    if label_or_int in (0, "0", "failure", False):
        return 0.0
    raise ValueError(f"Invalid episode_success: {label_or_int!r}")


def make_reward_chunk(start: int, chunk_length: int, episode_len: int, episode_success: Any, gamma: float) -> float:
    success = episode_success_to_float(episode_success)
    reward = 0.0
    terminal_index = episode_len - 1
    for k in range(chunk_length):
        idx = start + k
        if idx == terminal_index:
            reward += (gamma**k) * success
    return float(reward)


@dataclass
class EpisodeChunkInputs:
    x: np.ndarray
    action: np.ndarray
    reference: np.ndarray
    episode_success: Any
    is_intervention: np.ndarray | None = None
    episode_index: int = 0


def build_transitions_from_episode(
    episode: EpisodeChunkInputs,
    *,
    chunk_length: int = 10,
    stride: int = 2,
    gamma: float = 0.999,
) -> list[dict[str, np.ndarray | float | bool | int]]:
    """从已提取好的 x/action/reference 构造 flattened chunk transition。"""
    x = np.asarray(episode.x, dtype=np.float32)
    action = np.asarray(episode.action, dtype=np.float32)
    reference = np.asarray(episode.reference, dtype=np.float32)
    if len(x) != len(action) or len(action) != len(reference):
        raise ValueError("x/action/reference must have the same first dimension")

    intervention = (
        np.zeros((len(action),), dtype=np.bool_)
        if episode.is_intervention is None
        else np.asarray(episode.is_intervention, dtype=np.bool_).reshape(-1)
    )
    if len(intervention) != len(action):
        raise ValueError("is_intervention length mismatch")

    transitions: list[dict[str, np.ndarray | float | bool | int]] = []
    for start in make_chunk_starts(len(action), chunk_length, stride):
        end = start + chunk_length
        done = end == len(action)
        next_x = np.zeros_like(x[start]) if done else x[end]
        next_ref = np.zeros((chunk_length * action.shape[-1],), dtype=np.float32) if done else reference[end : end + chunk_length]
        if not done and len(next_ref) != chunk_length:
            # 按文档只产生 start+C <= T 的 chunk；next reference 不足时不能静默补齐。
            # TODO: Need checking!
            continue
        transitions.append(
            {
                "x": x[start],
                "action_chunk": action[start:end].reshape(-1),
                "reference_chunk": reference[start:end].reshape(-1),
                "reward_chunk": make_reward_chunk(start, chunk_length, len(action), episode.episode_success, gamma),
                "done": bool(done),
                "next_x": next_x,
                "next_reference_chunk": next_ref.reshape(-1),
                "is_intervention": bool(intervention[start:end].any()),
                "episode_index": int(episode.episode_index),
                "start_step": int(start),
            }
        )
    return transitions


def transition_dicts_to_batch(items: list[dict[str, Any]], device: torch.device | str = "cpu") -> RLTTransition:
    def stack_float(name: str) -> Tensor:
        return torch.as_tensor(np.stack([np.asarray(item[name], dtype=np.float32) for item in items]), device=device)

    return RLTTransition(
        x=stack_float("x"),
        action_chunk=stack_float("action_chunk"),
        reference_chunk=stack_float("reference_chunk"),
        reward_chunk=torch.as_tensor([float(item["reward_chunk"]) for item in items], dtype=torch.float32, device=device),
        done=torch.as_tensor([bool(item["done"]) for item in items], dtype=torch.bool, device=device),
        next_x=stack_float("next_x"),
        next_reference_chunk=stack_float("next_reference_chunk"),
        is_intervention=torch.as_tensor([bool(item["is_intervention"]) for item in items], dtype=torch.bool, device=device),
        episode_index=torch.as_tensor([int(item["episode_index"]) for item in items], dtype=torch.long, device=device),
        start_step=torch.as_tensor([int(item["start_step"]) for item in items], dtype=torch.long, device=device),
    )
