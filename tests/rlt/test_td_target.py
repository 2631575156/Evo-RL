#!/usr/bin/env python

import torch

from lerobot.policies.rlt.actor_critic import RLTActor, RLTTwinCritic
from lerobot.policies.rlt.configuration_rlt import RLTActorCriticConfig
from lerobot.policies.rlt.rlt_types import RLTTransition
from lerobot.policies.rlt.td3_trainer import compute_td3_target


def test_td3_target_shape() -> None:
    cfg = RLTActorCriticConfig(chunk_length=2, action_dim=3, proprio_dim=2, rl_token_dim=4)
    x_dim = cfg.rl_token_dim + cfg.proprio_dim
    chunk_dim = cfg.chunk_length * cfg.action_dim
    actor = RLTActor(x_dim, chunk_dim, (16,), std=0.0)
    critic = RLTTwinCritic(x_dim, chunk_dim, (16,))
    batch = RLTTransition(
        x=torch.zeros(5, x_dim),
        action_chunk=torch.zeros(5, chunk_dim),
        reference_chunk=torch.zeros(5, chunk_dim),
        reward_chunk=torch.ones(5),
        done=torch.zeros(5, dtype=torch.bool),
        next_x=torch.zeros(5, x_dim),
        next_reference_chunk=torch.zeros(5, chunk_dim),
        is_intervention=torch.zeros(5, dtype=torch.bool),
        episode_index=torch.zeros(5, dtype=torch.long),
        start_step=torch.zeros(5, dtype=torch.long),
    )
    target = compute_td3_target(batch, actor, critic, cfg)
    assert target.shape == (5,)
