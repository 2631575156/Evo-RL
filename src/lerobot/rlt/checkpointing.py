from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from lerobot.rlt.actor_critic import RLTActor, TwinQCritic
from lerobot.rlt.configuration_rlt import RLTPolicyConfig, RLTTokenConfig
from lerobot.rlt.normalization import RLTActionStateNormalizer
from lerobot.rlt.token_module import RLTokenModule


def save_token_checkpoint(path: Path, token_module: RLTokenModule, cfg: RLTTokenConfig, *, step: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "token_config": asdict(cfg),
            "token_module": token_module.state_dict(),
            "step": int(step),
        },
        path,
    )


def load_token_checkpoint(path: Path, device: torch.device | str) -> tuple[RLTokenModule, RLTTokenConfig, dict]:
    payload = torch.load(path, map_location=device)
    cfg = RLTTokenConfig(**payload["token_config"])
    module = RLTokenModule(cfg).to(device)
    module.load_state_dict(payload["token_module"])
    module.eval()
    return module, cfg, payload


def save_policy_checkpoint(
    path: Path,
    *,
    actor: RLTActor,
    critic: TwinQCritic,
    target_actor: RLTActor,
    target_critic: TwinQCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    cfg: RLTPolicyConfig,
    normalizer: RLTActionStateNormalizer,
    seen_replay_chunks: int,
    state_dim: int,
    action_dim: int,
    global_actor_step: int,
    global_critic_step: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_config": asdict(cfg),
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "target_actor": target_actor.state_dict(),
            "target_critic": target_critic.state_dict(),
            "actor_optimizer": actor_optimizer.state_dict(),
            "critic_optimizer": critic_optimizer.state_dict(),
            "normalizer": normalizer.state_dict(),
            "seen_replay_chunks": int(seen_replay_chunks),
            "state_dim": int(state_dim),
            "action_dim": int(action_dim),
            "global_actor_step": int(global_actor_step),
            "global_critic_step": int(global_critic_step),
        },
        path,
    )


def load_policy_checkpoint(path: Path, device: torch.device | str) -> dict[str, Any]:
    return torch.load(path, map_location=device)

