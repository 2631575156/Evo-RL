#!/usr/bin/env python

from __future__ import annotations

import torch
from torch import Tensor

from lerobot.policies.pi05.modeling_pi05 import PI05Policy, make_att_2d_masks
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


@torch.no_grad()
def extract_pi05_prefix_tokens(policy: PI05Policy, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """返回冻结 PI05 prefix final hidden states，供 RLT token module 使用。"""
    policy.eval()
    for param in policy.parameters():
        param.requires_grad_(False)

    images, img_masks = policy._preprocess_images(batch)  # noqa: SLF001
    token_ids = batch[f"{OBS_LANGUAGE_TOKENS}"]
    token_mask = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
    device = next(policy.parameters()).device
    token_ids = token_ids.to(device)
    token_mask = token_mask.to(device)

    prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
        images,
        img_masks,
        token_ids,
        token_mask,
    )

    if (
        policy.model.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        == torch.bfloat16
    ):
        prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_att_4d = policy.model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    (prefix_out, _), _ = policy.model.paligemma_with_expert.forward(
        attention_mask=prefix_att_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=False,
    )

    return prefix_out.to(torch.float32), prefix_pad_masks.to(torch.bool)
