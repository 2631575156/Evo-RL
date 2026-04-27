#!/usr/bin/env python

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from lerobot.policies.rlt.actor_critic import RLTActor, RLTTwinCritic
from lerobot.policies.rlt.configuration_rlt import RLTActorCriticConfig
from lerobot.policies.rlt.rlt_types import RLTTransition


def soft_update(src: nn.Module, tgt: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for p, p_tgt in zip(src.parameters(), tgt.parameters(), strict=True):
            p_tgt.data.mul_(1.0 - tau).add_(tau * p.data)


def reference_dropout_probability(step: int, p_min: float, p_max: float, schedule_steps: int) -> float:
    if schedule_steps <= 0:
        return float(p_max)
    ratio = min(max(step / schedule_steps, 0.0), 1.0)
    return float(p_min + ratio * (p_max - p_min))


def apply_reference_dropout(ref: torch.Tensor, step: int, cfg: RLTActorCriticConfig):
    p = reference_dropout_probability(
        step,
        cfg.reference_dropout_min,
        cfg.reference_dropout_max,
        cfg.reference_dropout_schedule_steps,
    )
    mask = torch.rand(ref.shape[0], 1, device=ref.device) < p
    dropped_ref = torch.where(mask, torch.zeros_like(ref), ref)
    beta_eff = torch.where(
        mask.squeeze(1),
        torch.zeros(ref.shape[0], device=ref.device),
        torch.full((ref.shape[0],), cfg.beta, device=ref.device),
    )
    return dropped_ref, beta_eff, mask.squeeze(1)


@torch.no_grad()
def compute_td3_target(
    batch: RLTTransition,
    actor_tgt: RLTActor,
    critic_tgt: RLTTwinCritic,
    cfg: RLTActorCriticConfig,
) -> torch.Tensor:
    next_a = actor_tgt.sample(batch.next_x, batch.next_reference_chunk, deterministic=True)
    noise = torch.randn_like(next_a) * cfg.target_noise_std
    noise = noise.clamp(-cfg.target_noise_clip, cfg.target_noise_clip)
    next_a = (next_a + noise).clamp(-1.0, 1.0)

    q1_t, q2_t = critic_tgt(batch.next_x, next_a)
    q_t = torch.minimum(q1_t, q2_t)
    return batch.reward_chunk + (1.0 - batch.done.float()) * (cfg.gamma**cfg.chunk_length) * q_t


def update_critic(
    batch: RLTTransition,
    actor_tgt: RLTActor,
    critic: RLTTwinCritic,
    critic_tgt: RLTTwinCritic,
    critic_optim: torch.optim.Optimizer,
    cfg: RLTActorCriticConfig,
) -> dict[str, float]:
    target = compute_td3_target(batch, actor_tgt, critic_tgt, cfg)
    q1, q2 = critic(batch.x, batch.action_chunk)
    loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)

    critic_optim.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
    critic_optim.step()
    return {"critic_loss": float(loss.detach())}


def update_actor(
    batch: RLTTransition,
    actor: RLTActor,
    critic: RLTTwinCritic,
    actor_optim: torch.optim.Optimizer,
    global_actor_step: int,
    cfg: RLTActorCriticConfig,
) -> dict[str, float]:
    ref_in, beta_eff, dropout_mask = apply_reference_dropout(batch.reference_chunk, global_actor_step, cfg)
    action = actor.sample(batch.x, ref_in, deterministic=True)
    q = critic.q1(batch.x, action)

    # BC loss 始终对原始 reference 计算；dropout 样本仅令 beta_eff=0。
    bc = ((action - batch.reference_chunk) ** 2).sum(dim=-1)
    loss = (-q + beta_eff * bc).mean()

    actor_optim.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    actor_optim.step()
    return {
        "actor_loss": float(loss.detach()),
        "actor_q": float(q.mean().detach()),
        "bc_loss": float(bc.mean().detach()),
        "ref_dropout_rate": float(dropout_mask.float().mean().detach()),
    }


@dataclass
class RLTTrainerState:
    num_update_groups: int = 0
    num_actor_updates: int = 0
    num_critic_updates: int = 0
    num_seen_replay_transitions: int = 0


class RLTTD3Trainer:
    def __init__(
        self,
        actor: RLTActor,
        critic: RLTTwinCritic,
        cfg: RLTActorCriticConfig,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.cfg = cfg
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.actor_tgt = deepcopy(actor).to(self.device)
        self.critic_tgt = deepcopy(critic).to(self.device)
        self.actor_tgt.load_state_dict(self.actor.state_dict())
        self.critic_tgt.load_state_dict(self.critic.state_dict())
        self.actor_optim = torch.optim.AdamW(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = torch.optim.AdamW(self.critic.parameters(), lr=cfg.critic_lr)
        self.state = RLTTrainerState()

    def update_group(self, batch_sampler: Callable[[], RLTTransition]) -> dict[str, object]:
        metrics: dict[str, object] = {}
        for critic_idx in range(self.cfg.critic_updates_per_actor_update):
            batch = batch_sampler()
            metrics[f"critic_{critic_idx}"] = update_critic(
                batch,
                self.actor_tgt,
                self.critic,
                self.critic_tgt,
                self.critic_optim,
                self.cfg,
            )
            self.state.num_critic_updates += 1

        batch = batch_sampler()
        metrics["actor"] = update_actor(
            batch,
            self.actor,
            self.critic,
            self.actor_optim,
            self.state.num_actor_updates,
            self.cfg,
        )
        self.state.num_actor_updates += 1
        self.state.num_update_groups += 1
        soft_update(self.actor, self.actor_tgt, self.cfg.tau)
        soft_update(self.critic, self.critic_tgt, self.cfg.tau)
        return metrics
