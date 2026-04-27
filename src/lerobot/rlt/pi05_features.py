from __future__ import annotations

import logging
import re
from contextlib import nullcontext
from pathlib import Path

import torch

from lerobot.policies.pi05.modeling_pi05 import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    PI05Policy,
    make_att_2d_masks,
)
from lerobot.scripts.lerobot_arx5_infer import _load_policy_bundle

logger = logging.getLogger(__name__)

_PI05_IMAGE_SLOT_PATTERN = re.compile(r"^(?P<prefix>.*)\_\d+\_rgb$")


def freeze_module(module: torch.nn.Module) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad = False


def load_pi05_bundle(
    base_policy_path: str,
    *,
    device: str | None = None,
    stats_path: Path | None = None,
):
    _policy_cfg, policy, preprocessor, postprocessor, torch_device = _load_policy_bundle(
        policy_path=base_policy_path,
        device_override=device,
        stats_path=stats_path,
    )
    freeze_module(policy)
    return policy, preprocessor, postprocessor, torch_device


def _pi05_image_slot_base_key(key: str) -> str:
    match = _PI05_IMAGE_SLOT_PATTERN.match(key)
    if match is None:
        return key
    return str(match.group("prefix"))


def _apply_pi05_image_key_aliases(
    policy: PI05Policy,
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Backfill PI05 image slot aliases without overriding existing keys.

    PI05 commonly expects keys like `observation.images.base_0_rgb`, while some
    datasets store `observation.images.base`. This function preserves the original
    batch and only adds missing aliases when a lossless mapping is possible.
    """
    expected_image_keys = list(policy.config.image_features.keys())
    if not expected_image_keys:
        return batch

    by_base: dict[str, list[str]] = {}
    for expected_key in expected_image_keys:
        base_key = _pi05_image_slot_base_key(expected_key)
        by_base.setdefault(base_key, []).append(expected_key)

    aliased_batch = batch
    added_pairs: list[tuple[str, str]] = []
    for base_key, expected_keys in by_base.items():
        if base_key not in batch:
            continue
        for expected_key in expected_keys:
            if expected_key in batch:
                continue
            if aliased_batch is batch:
                aliased_batch = dict(batch)
            aliased_batch[expected_key] = batch[base_key]
            added_pairs.append((expected_key, base_key))

    if added_pairs:
        preview = ", ".join(f"{dst}<-{src}" for dst, src in added_pairs[:6])
        if len(added_pairs) > 6:
            preview = f"{preview}, ..."
        # logger.info("Applied PI05 image key aliases: %s", preview)
    return aliased_batch


@torch.no_grad()
def extract_pi05_vlm_final_embeddings(
    policy: PI05Policy,
    batch: dict[str, torch.Tensor],
    *,
    drop_language_embeddings: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return VLM prefix final hidden states and valid-token mask."""
    batch = _apply_pi05_image_key_aliases(policy, batch)
    images, img_masks = policy._preprocess_images(batch)  # noqa: SLF001
    tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
    masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
    prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(images, img_masks, tokens, masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    att_4d = policy.model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001
    policy.model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    (prefix_out, _), _ = policy.model.paligemma_with_expert.forward(
        attention_mask=att_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=False,
    )
    prefix_out = prefix_out.detach().to(torch.float32)
    prefix_pad_masks = prefix_pad_masks.detach()

    if not drop_language_embeddings:
        return prefix_out, prefix_pad_masks

    image_token_count = int(prefix_out.shape[1] - tokens.shape[1])
    if image_token_count <= 0:
        # TODO: Need checking! 当前实现要求至少有一个真实相机输入；无图像时回退到完整 prefix。
        return prefix_out, prefix_pad_masks
    return prefix_out[:, :image_token_count, :], prefix_pad_masks[:, :image_token_count]


@torch.no_grad()
def sample_pi05_reference_chunk(
    policy: PI05Policy,
    preprocessor,
    postprocessor,
    batch: dict[str, torch.Tensor],
    *,
    chunk_length: int,
    use_amp: bool = True,
) -> torch.Tensor:
    device = next(policy.parameters()).device
    with torch.autocast(device_type=device.type) if device.type == "cuda" and use_amp else nullcontext():
        processed = preprocessor(batch)
        action_chunk = policy.predict_action_chunk(processed)
        action_chunk = postprocessor(action_chunk)
    return action_chunk[:, :chunk_length].detach().to(torch.float32)

