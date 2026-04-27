#!/usr/bin/env python

from __future__ import annotations

import torch
from torch import Tensor, nn

from lerobot.policies.rlt.actor_critic import RLTActor
from lerobot.policies.rlt.normalization import ActionQuantileNormalizer, clip_physical_action_delta
from lerobot.policies.rlt.pi05_token_hook import extract_pi05_prefix_tokens
from lerobot.policies.rlt.token_module import RLTTokenModule
from lerobot.utils.constants import OBS_STATE


class RLTPolicy(nn.Module):
    def __init__(
        self,
        vla_policy: nn.Module,
        token_module: RLTTokenModule,
        actor: RLTActor,
        normalizer: ActionQuantileNormalizer,
        *,
        chunk_length: int = 10,
        max_action_delta: float | None = None,
    ) -> None:
        super().__init__()
        self.vla_policy = vla_policy
        self.token_module = token_module
        self.actor = actor
        self.normalizer = normalizer
        self.chunk_length = int(chunk_length)
        self.max_action_delta = max_action_delta
        self._previous_action: Tensor | None = None

        self.vla_policy.eval()
        self.token_module.eval()
        self.actor.eval()
        for module in (self.vla_policy, self.token_module):
            for param in module.parameters():
                param.requires_grad_(False)

    @torch.no_grad()
    def encode_observation(self, batch: dict[str, Tensor]) -> Tensor:
        tokens, mask = extract_pi05_prefix_tokens(self.vla_policy, batch)
        z_rl = self.token_module.encode(tokens, mask)
        state = batch[OBS_STATE].to(z_rl.device, dtype=torch.float32)
        return torch.cat([z_rl, state], dim=-1)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], deterministic: bool = True) -> Tensor:
        vla_chunk = self.vla_policy.predict_action_chunk(batch)[:, : self.chunk_length].to(torch.float32)
        x = self.encode_observation(batch)
        ref_norm = self.normalizer.to(vla_chunk.device).normalize(vla_chunk).flatten(start_dim=1)
        actor_norm = self.actor.sample(x, ref_norm, deterministic=deterministic)
        action = self.normalizer.to(actor_norm.device).inverse(actor_norm.view(vla_chunk.shape))
        if self._previous_action is not None:
            action[:, 0] = clip_physical_action_delta(action[:, 0], self._previous_action, self.max_action_delta)
        self._previous_action = action[:, -1].detach()
        return action
