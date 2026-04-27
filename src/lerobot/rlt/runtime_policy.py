from __future__ import annotations

import torch

from lerobot.rlt.actor_critic import RLTActor
from lerobot.rlt.checkpointing import load_policy_checkpoint, load_token_checkpoint
from lerobot.rlt.configuration_rlt import RLTPolicyConfig
from lerobot.rlt.normalization import RLTActionStateNormalizer
from lerobot.rlt.pi05_features import extract_pi05_vlm_final_embeddings, load_pi05_bundle
from lerobot.utils.constants import OBS_STR


class IdentityProcessor:
    def reset(self) -> None:
        return None

    def __call__(self, batch):
        return batch


class RLTRuntimePolicy:
    """Runtime wrapper whose interface matches LeRobot policy.predict_action_chunk."""

    def __init__(
        self,
        *,
        base_policy_path: str,
        token_checkpoint,
        policy_checkpoint,
        device: str | None,
        stats_path=None,
        deterministic: bool,
        exploration_std: float | None = None,
    ):
        self.base_policy, self.base_preprocessor, self.base_postprocessor, self.device = load_pi05_bundle(
            base_policy_path,
            device=device,
            stats_path=stats_path,
        )
        self.token_module, _token_cfg, _token_payload = load_token_checkpoint(token_checkpoint, self.device)
        payload = load_policy_checkpoint(policy_checkpoint, self.device)
        self.cfg = RLTPolicyConfig(**payload["policy_config"])
        if exploration_std is not None:
            self.cfg.actor_fixed_std = float(exploration_std)
        self.normalizer = RLTActionStateNormalizer.load_state_dict(payload["normalizer"]).to(self.device)
        self.actor = RLTActor(int(payload["state_dim"]), int(payload["action_dim"]), self.cfg).to(self.device)
        self.actor.load_state_dict(payload["actor"])
        self.actor.eval()
        self.deterministic = deterministic
        for module in (self.token_module, self.actor):
            module.eval()
            for param in module.parameters():
                param.requires_grad = False

    def reset(self) -> None:
        reset = getattr(self.base_policy, "reset", None)
        if reset is not None:
            reset()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        raw_state = batch[f"{OBS_STR}.state"].to(self.device).float().clone()
        processed = self.base_preprocessor(batch)
        z, pad_mask = extract_pi05_vlm_final_embeddings(
            self.base_policy,
            processed,
            drop_language_embeddings=True,
        )
        z_rl = self.token_module.encode(z, pad_mask=pad_mask).to(torch.float32)
        state_norm = self.normalizer.normalize_state(raw_state)
        x = torch.cat([z_rl, state_norm], dim=-1)

        base_chunk = self.base_policy.predict_action_chunk(processed)
        ref_raw = self.base_postprocessor(base_chunk)[:, : self.cfg.chunk_length].to(torch.float32)
        ref_norm = self.normalizer.normalize_action(ref_raw).flatten(start_dim=1)
        action_norm = self.actor.sample(
            x,
            ref_norm,
            deterministic=self.deterministic,
            clip=self.cfg.action_norm_clip,
        )
        action_norm = action_norm.view(ref_raw.shape[0], self.cfg.chunk_length, -1)
        action_raw = self.normalizer.unnormalize_action(action_norm)
        return action_raw

