#!/usr/bin/env python

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import json


@dataclass
class RLTTokenConfig:
    vla_embedding_dim: int = 2048
    rl_token_dim: int = 2048
    encoder_hidden_dim: int = 4096
    encoder_layers: int = 3
    decoder_layers: int = 3
    decoder_heads: int = 8
    decoder_ffn_hidden_dim: int = 4096
    max_reconstruct_tokens: int = 256
    dropout: float = 0.0
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 16
    steps: int = 20000
    save_freq: int = 2000
    grad_clip_norm: float = 1.0
    dtype: str = "bfloat16"


@dataclass
class RLTActorCriticConfig:
    chunk_length: int = 10
    action_dim: int = 14
    proprio_dim: int = 14
    rl_token_dim: int = 2048
    actor_hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    critic_hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    actor_std: float = 0.05
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    gamma: float = 0.999
    tau: float = 0.005
    target_noise_std: float = 0.02
    target_noise_clip: float = 0.05
    beta: float = 0.05
    reference_dropout_min: float = 0.05
    reference_dropout_max: float = 0.50
    reference_dropout_schedule_steps: int = 20000
    update_to_data_ratio: int = 5
    critic_updates_per_actor_update: int = 2
    batch_size: int = 256
    replay_capacity: int = 200000


@dataclass
class RLTDataConfig:
    control_hz: int = 50
    vla_horizon: int = 50
    chunk_length: int = 10
    stride: int = 2
    warmup_steps: int = 1000
    action_dim: int = 14
    proprio_dim: int = 14
    whole_episode_is_critical: bool = True


@dataclass
class RLTConfig:
    token: RLTTokenConfig = field(default_factory=RLTTokenConfig)
    rl: RLTActorCriticConfig = field(default_factory=RLTActorCriticConfig)
    data: RLTDataConfig = field(default_factory=RLTDataConfig)
    base_policy_type: str = "pi05"
    alpha_vla_finetune: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RLTConfig":
        token = RLTTokenConfig(**data.get("token", {}))
        rl_data = data.get("rl", {})
        if "actor_hidden_dims" in rl_data:
            rl_data["actor_hidden_dims"] = tuple(rl_data["actor_hidden_dims"])
        if "critic_hidden_dims" in rl_data:
            rl_data["critic_hidden_dims"] = tuple(rl_data["critic_hidden_dims"])
        rl = RLTActorCriticConfig(**rl_data)
        data_cfg = RLTDataConfig(**data.get("data", {}))
        return cls(
            token=token,
            rl=rl,
            data=data_cfg,
            base_policy_type=data.get("base_policy_type", "pi05"),
            alpha_vla_finetune=float(data.get("alpha_vla_finetune", 0.0)),
        )


def save_rlt_config(config: RLTConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_rlt_config(path: Path) -> RLTConfig:
    return RLTConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
