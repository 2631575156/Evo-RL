#!/usr/bin/env python

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from lerobot.policies.rlt.actor_critic import RLTActor, RLTTwinCritic
from lerobot.policies.rlt.configuration_rlt import RLTActorCriticConfig, RLTConfig, RLTTokenConfig
from lerobot.policies.rlt.token_module import RLTTokenModule


def make_token_module(cfg: RLTTokenConfig) -> RLTTokenModule:
    return RLTTokenModule(
        vla_embedding_dim=cfg.vla_embedding_dim,
        rl_token_dim=cfg.rl_token_dim,
        encoder_hidden_dim=cfg.encoder_hidden_dim,
        decoder_layers=cfg.decoder_layers,
        decoder_heads=cfg.decoder_heads,
        decoder_ffn_hidden_dim=cfg.decoder_ffn_hidden_dim,
        max_reconstruct_tokens=cfg.max_reconstruct_tokens,
    )


def make_actor_critic(cfg: RLTActorCriticConfig) -> tuple[RLTActor, RLTTwinCritic]:
    x_dim = cfg.rl_token_dim + cfg.proprio_dim
    chunk_dim = cfg.chunk_length * cfg.action_dim
    return (
        RLTActor(x_dim, chunk_dim, cfg.actor_hidden_dims, cfg.actor_std),
        RLTTwinCritic(x_dim, chunk_dim, cfg.critic_hidden_dims),
    )


def torch_load_state(path: Path, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    data = torch.load(path, map_location=map_location)
    if isinstance(data, dict) and "model" in data:
        return data["model"]
    if isinstance(data, dict) and "state_dict" in data:
        return data["state_dict"]
    if not isinstance(data, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(data)!r}")
    return data


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def copy_last_checkpoint(step_dir: Path, last_dir: Path) -> None:
    last_dir.mkdir(parents=True, exist_ok=True)
    for src in step_dir.iterdir():
        if src.is_file():
            (last_dir / src.name).write_bytes(src.read_bytes())


def config_from_cli_defaults() -> RLTConfig:
    return RLTConfig()
