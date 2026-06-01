#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import logging
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

# Ensure imports resolve to the current workspace source tree first.
SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, pad_vector
from lerobot.processor.tokenizer_processor import TokenizerProcessorStep
from lerobot.utils.constants import ACTION, OBS_STATE, OPENPI_ATTENTION_MASK_VALUE
from lerobot.utils.import_utils import _transformers_available, register_third_party_plugins
from lerobot.utils.utils import auto_select_torch_device, get_safe_torch_device, init_logging

DEFAULT_CHECKPOINT_PATH = (
    "/root/nas/jiangshaohan/outputs/subtask_30k_5e-5_print/checkpoints/030000/pretrained_model"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PI05 subtask+action offline inference on training data."
    )
    parser.add_argument("--checkpoint-path", type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g. cuda or cuda:0")
    parser.add_argument("--sample-index", type=int, default=None, help="Run a single sample index")
    parser.add_argument("--start-index", type=int, default=0, help="Start index when sample-index is not set")
    parser.add_argument("--num-samples", type=int, default=1, help="Number of samples to run")
    parser.add_argument("--max-subtask-tokens", type=int, default=32)
    parser.add_argument("--dataset-root", type=str, default=None, help="Optional override for dataset root")
    parser.add_argument("--dataset-repo-id", type=str, default=None, help="Optional override for dataset repo_id")
    parser.add_argument("--data-chunk-index", type=int, default=None, help="Optional chunk index filter for data files")
    parser.add_argument("--data-file-start", type=int, default=None, help="Optional start file index filter (inclusive)")
    parser.add_argument("--data-file-end", type=int, default=None, help="Optional end file index filter (inclusive)")
    parser.add_argument("--log-file", type=str, default=None)
    return parser.parse_args()


def _to_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return int(value.item())
    if isinstance(value, np.generic):
        return int(value.item())
    return int(value)


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    return np.asarray(value)


def _clean_text(text: str) -> str:
    return text.strip().replace("_", " ").replace("\n", " ")


def _find_tokenizer(preprocessor) -> Any:
    for step in preprocessor.steps:
        if isinstance(step, TokenizerProcessorStep):
            return step.input_tokenizer

    for step in preprocessor.steps:
        tokenizer = getattr(step, "input_tokenizer", None)
        if tokenizer is not None:
            return tokenizer

    raise RuntimeError("Could not find tokenizer in preprocessor pipeline steps.")


def _find_tokenizer_step(preprocessor) -> TokenizerProcessorStep:
    for step in preprocessor.steps:
        if isinstance(step, TokenizerProcessorStep):
            return step

    raise RuntimeError("Could not find TokenizerProcessorStep in preprocessor pipeline steps.")


def _build_state_str(normalized_state: torch.Tensor, max_state_dim: int) -> str:
    if normalized_state.ndim == 1:
        normalized_state = normalized_state.unsqueeze(0)

    state_padded = pad_vector(normalized_state, max_state_dim)
    state_np = state_padded[0].detach().cpu().numpy()
    discretized = np.digitize(state_np, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
    return " ".join(str(int(x)) for x in discretized.tolist())


def _build_subtask_prefix_prompt(task: str, normalized_state: torch.Tensor, max_state_dim: int) -> str:
    # NOTE: no trailing space after "Subtask:". SentencePiece would otherwise emit a
    # standalone "▁" token that never appears in the training prompt (where the
    # subtask text immediately follows, absorbing the space). Ending the prefix at
    # ":" matches training's CE input position exactly.
    state_str = _build_state_str(normalized_state, max_state_dim)
    cleaned_task = _clean_text(task)
    return f"Task: {cleaned_task}, State: {state_str}, Subtask:"


def _build_action_prompt(task: str, normalized_state: torch.Tensor, max_state_dim: int, subtask: str) -> str:
    state_str = _build_state_str(normalized_state, max_state_dim)
    cleaned_task = _clean_text(task)
    cleaned_subtask = _clean_text(subtask)
    return f"Task: {cleaned_task}, State: {state_str}, Subtask: {cleaned_subtask};\nAction: "


def _count_prompt_tokens(tokenizer, prompt: str) -> int:
    tokenized = tokenizer(
        prompt,
        return_tensors="pt",
        padding=False,
        truncation=False,
    )
    return int(tokenized["attention_mask"][0].sum().item())


def _scaled_lang_embed(policy, token_ids: torch.Tensor) -> torch.Tensor:
    """Embed language tokens and apply the sqrt(dim) scaling used inside embed_prefix."""
    emb = policy.model.paligemma_with_expert.embed_language_tokens(token_ids)
    return emb * math.sqrt(emb.shape[-1])


def _resolve_tail_token_ids(tokenizer, device: torch.device) -> torch.Tensor:
    """Tokenize the literal tail ';\\nAction: ' so we can append it after the AR-generated subtask.

    Matches training's processor template: ``head + segment + "\\nAction: "`` where ``segment`` ends
    with ``;``. We rely on the AR loop to emit ``;`` itself, so the tail is just ``\\nAction: ``.
    """
    encoded = tokenizer("\nAction: ", add_special_tokens=False, return_tensors="pt")
    return encoded["input_ids"].to(device=device, dtype=torch.long)


def _resolve_semicolon_token_id(tokenizer) -> int:
    """Best-effort lookup of the standalone ';' token id used as the subtask terminator."""
    ids = tokenizer(";", add_special_tokens=False)["input_ids"]
    if len(ids) == 1:
        return int(ids[0])
    # Fall back: take the last id from a context that ends in ';'.
    ids = tokenizer("a;", add_special_tokens=False)["input_ids"]
    return int(ids[-1])


def _build_4d_mask(
    cached_pad_mask: torch.Tensor,
    new_q_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """4D attention mask for KV-cache extension.

    ``cached_pad_mask`` has shape ``[B, cached_len]`` (True = valid cached position).
    Returns a ``[B, 1, new_q_len, cached_len + new_q_len]`` float mask where new queries
    can see (i) every valid cached position and (ii) every other new query in the same
    forward (bidirectional within the new block). This matches the training behavior of
    the ``\\nAction:`` segment (mask_ar=0, same block as the last subtask token) and is
    also correct for a single AR step (where new_q_len=1 and the "bidirectional" block
    is trivially just the single new query).
    """
    bsize, cached_len = cached_pad_mask.shape
    cached_part = cached_pad_mask[:, None, None, :].expand(bsize, 1, new_q_len, cached_len)
    new_block = torch.ones(bsize, 1, new_q_len, new_q_len, dtype=torch.bool, device=device)
    visible = torch.cat([cached_part, new_block], dim=-1)
    return torch.where(
        visible,
        torch.zeros((), dtype=dtype, device=device),
        torch.tensor(OPENPI_ATTENTION_MASK_VALUE, dtype=dtype, device=device),
    )


def _prefill_subtask_inference(
    policy,
    tokenizer,
    images,
    img_masks,
    prefix_token_ids: torch.Tensor,
    prefix_masks: torch.Tensor,
    tail_token_ids: torch.Tensor,
    semicolon_token_id: int,
    max_subtask_tokens: int,
) -> dict[str, Any]:
    """End-to-end prefix prefill + AR subtask + tail mini-prefill via KV cache extension.

    Phase A: full forward over (images + prefix prompt) with ``use_cache=True`` to build
             the KV cache. Last prefix-position hidden gives logits for the first
             subtask token.
    Phase B: incremental AR — each step embeds a single new token, runs ``forward`` with
             the existing past_key_values to extend the cache by one position, and reads
             logits for the next token. Terminates on ``;``, EOS, special token, or
             ``max_subtask_tokens``.
    Phase C: mini-prefill of the literal ``\\nAction: `` tail (one forward over K tokens)
             so the cache ends in the exact same prefix layout the action expert was
             trained against.

    Returns the extended KV cache plus the cumulative pad mask used by ``denoise_step``.
    """
    device = next(policy.parameters()).device
    bsize = prefix_token_ids.shape[0]
    if bsize != 1:
        raise NotImplementedError("Prefill subtask inference currently assumes batch size 1.")

    # Force eager attention for both towers to avoid SDPA bias dtype mismatch in bf16.
    policy.model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    policy.model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

    all_special_ids = set(tokenizer.all_special_ids)
    eos_token_id = tokenizer.eos_token_id

    # --- Phase A: prefill prefix (images + "Task:..., Subtask:") ---
    prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
        images, img_masks, prefix_token_ids, prefix_masks
    )
    prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_4d = policy.model._prepare_attention_masks_4d(prefix_att_2d).to(prefix_embs.dtype)  # noqa: SLF001

    (prefix_out, _), past_key_values = policy.model.paligemma_with_expert.forward(
        attention_mask=prefix_att_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    lm_head = policy.model.paligemma_with_expert.paligemma.lm_head
    last_pos = prefix_pad_masks.to(torch.long).sum(dim=1) - 1  # [B]
    batch_idx = torch.arange(bsize, device=device)
    last_hidden = prefix_out[batch_idx, last_pos]
    logits = lm_head(last_hidden)

    cached_len = prefix_embs.shape[1]
    cumulative_pad_mask = prefix_pad_masks.clone()
    mask_dtype = prefix_embs.dtype

    # --- Phase B: AR decode (one token per forward, KV cache extends each step) ---
    generated_ids: list[int] = []
    stop_reason = "max_subtask_tokens"
    used_special_fallback = False

    for _ in range(max_subtask_tokens):
        next_id = int(torch.argmax(logits, dim=-1).item())
        if next_id in all_special_ids:
            alt_logits = logits.clone()
            valid_specials = [sid for sid in all_special_ids if 0 <= sid < alt_logits.shape[-1]]
            if valid_specials:
                alt_logits[:, valid_specials] = torch.finfo(alt_logits.dtype).min
            alt_id = int(torch.argmax(alt_logits, dim=-1).item())
            if alt_id not in all_special_ids:
                next_id = alt_id
                used_special_fallback = True

        generated_ids.append(next_id)

        new_ids = torch.tensor([[next_id]], dtype=torch.long, device=device)
        new_emb = _scaled_lang_embed(policy, new_ids).to(mask_dtype)
        att_4d = _build_4d_mask(cumulative_pad_mask, new_q_len=1, dtype=mask_dtype, device=device)
        new_position_ids = torch.tensor([[cached_len]], dtype=torch.long, device=device)

        (new_out, _), past_key_values = policy.model.paligemma_with_expert.forward(
            attention_mask=att_4d,
            position_ids=new_position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[new_emb, None],
            use_cache=True,
        )

        cached_len += 1
        cumulative_pad_mask = torch.cat(
            [cumulative_pad_mask, torch.ones(bsize, 1, dtype=torch.bool, device=device)], dim=1
        )

        if next_id == semicolon_token_id:
            stop_reason = "semicolon"
            break
        if eos_token_id is not None and next_id == eos_token_id:
            stop_reason = "eos_token"
            break
        if next_id in all_special_ids:
            stop_reason = "special_token"
            break

        # Safety net: catch ';' that the tokenizer might have merged into a longer token.
        decoded_so_far = tokenizer.decode(generated_ids, skip_special_tokens=True)
        if ";" in decoded_so_far:
            stop_reason = "semicolon_via_decode"
            break

        logits = lm_head(new_out[:, 0, :])

    # --- Phase C: mini-prefill the "\nAction: " tail in one shot (bidirectional within tail) ---
    tail_ids = tail_token_ids.to(device=device, dtype=torch.long)
    if tail_ids.dim() == 1:
        tail_ids = tail_ids.unsqueeze(0)
    if tail_ids.shape[0] == 1 and bsize > 1:
        tail_ids = tail_ids.expand(bsize, -1)
    K = tail_ids.shape[1]
    tail_emb = _scaled_lang_embed(policy, tail_ids).to(mask_dtype)
    tail_att_4d = _build_4d_mask(cumulative_pad_mask, new_q_len=K, dtype=mask_dtype, device=device)
    tail_position_ids = (
        torch.arange(cached_len, cached_len + K, device=device).unsqueeze(0).expand(bsize, -1)
    )

    (_, _), past_key_values = policy.model.paligemma_with_expert.forward(
        attention_mask=tail_att_4d,
        position_ids=tail_position_ids,
        past_key_values=past_key_values,
        inputs_embeds=[tail_emb, None],
        use_cache=True,
    )

    cached_len += K
    cumulative_pad_mask = torch.cat(
        [cumulative_pad_mask, torch.ones(bsize, K, dtype=torch.bool, device=device)], dim=1
    )

    raw_subtask = tokenizer.decode(generated_ids, skip_special_tokens=True)
    clean_subtask = raw_subtask.split(";", 1)[0] if ";" in raw_subtask else raw_subtask
    clean_subtask = clean_subtask.strip()

    return {
        "generated_ids": generated_ids,
        "raw_subtask": raw_subtask,
        "clean_subtask": clean_subtask,
        "stop_reason": stop_reason,
        "used_special_fallback": used_special_fallback,
        "past_key_values": past_key_values,
        "cumulative_pad_mask": cumulative_pad_mask,
        "cached_len": cached_len,
        "prefix_token_count": int(prefix_pad_masks.sum().item()),
    }


def _denoise_actions_with_cache(
    policy,
    past_key_values,
    cumulative_pad_mask: torch.Tensor,
    num_steps: int | None = None,
) -> torch.Tensor:
    """Phase D: flow-matching denoising consuming the prefilled KV cache only.

    Reuses ``PI05Pytorch.denoise_step`` so the action-expert side of the joint forward is
    bit-identical with ``sample_actions``; the cache stays unchanged for all denoise steps.
    Returns actions sliced to the dataset's original action dim.
    """
    model = policy.model
    config = policy.config
    device = next(model.parameters()).device

    if num_steps is None:
        num_steps = config.num_inference_steps

    bsize = cumulative_pad_mask.shape[0]
    noise_shape = (bsize, config.chunk_size, config.max_action_dim)
    x_t = model.sample_noise(noise_shape, device)
    dt = -1.0 / num_steps

    for step in range(num_steps):
        time = 1.0 + step * dt
        time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)
        v_t = model.denoise_step(
            prefix_pad_masks=cumulative_pad_mask,
            past_key_values=past_key_values,
            x_t=x_t,
            timestep=time_tensor,
        )
        x_t = x_t + dt * v_t

    original_dim = config.output_features[ACTION].shape[0]
    return x_t[:, :, :original_dim]


def _compute_action_metrics(pred_action: np.ndarray, gt_action: np.ndarray) -> tuple[float, float]:
    pred = np.asarray(pred_action)
    gt = np.asarray(gt_action)

    if pred.ndim == 3 and pred.shape[0] == 1:
        pred = pred[0]
    if gt.ndim == 3 and gt.shape[0] == 1:
        gt = gt[0]

    if pred.ndim == 1:
        pred = pred[None, :]
    if gt.ndim == 1:
        gt = gt[None, :]

    t = min(pred.shape[0], gt.shape[0])
    d = min(pred.shape[1], gt.shape[1])
    if t == 0 or d == 0:
        return float("nan"), float("nan")

    pred_eval = pred[:t, :d]
    gt_eval = gt[:t, :d]
    l1 = float(np.mean(np.abs(pred_eval - gt_eval)))
    mse = float(np.mean((pred_eval - gt_eval) ** 2))
    return l1, mse


def _select_episodes_by_data_file_range(
    repo_id: str,
    root: str | Path | None,
    revision: str | None,
    chunk_index: int,
    file_start: int,
    file_end: int,
) -> list[int]:
    if file_start < 0 or file_end < 0:
        raise ValueError("data file index range must be non-negative")
    if file_start > file_end:
        raise ValueError(f"data file range is invalid: start={file_start}, end={file_end}")

    ds_meta = LeRobotDatasetMetadata(repo_id, root=root, revision=revision)
    selected_episodes: list[int] = []

    for ep_idx, ep_meta in enumerate(ds_meta.episodes):
        ep_chunk = int(ep_meta["data/chunk_index"])
        ep_file = int(ep_meta["data/file_index"])
        if ep_chunk == chunk_index and file_start <= ep_file <= file_end:
            selected_episodes.append(ep_idx)

    if not selected_episodes:
        raise ValueError(
            "No episodes matched data file filter: "
            f"chunk={chunk_index}, file=[{file_start}, {file_end}]"
        )

    return selected_episodes


def _select_indices(dataset_len: int, sample_index: int | None, start_index: int, num_samples: int) -> list[int]:
    if sample_index is not None:
        if sample_index < 0 or sample_index >= dataset_len:
            raise IndexError(f"sample_index={sample_index} out of range [0, {dataset_len - 1}]")
        return [sample_index]

    if num_samples == -1:
        return list(range(start_index, dataset_len))
    if num_samples <= 0:
        raise ValueError("num_samples must be positive, or -1 for all remaining samples")
    if start_index < 0 or start_index >= dataset_len:
        raise IndexError(f"start_index={start_index} out of range [0, {dataset_len - 1}]")

    end = min(start_index + num_samples, dataset_len)
    return list(range(start_index, end))


def run_subtask_inference(args: argparse.Namespace) -> None:
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_path}")

    if not _transformers_available:
        raise ImportError(
            "PI05 subtask inference requires the 'transformers' package. "
            "Please activate the training environment (or install transformers) and retry."
        )

    init_logging(log_file=Path(args.log_file) if args.log_file else None, file_level="INFO")
    np.set_printoptions(precision=6, suppress=True, linewidth=220, threshold=1_000_000)

    if args.device is not None:
        device = get_safe_torch_device(args.device, log=True)
    else:
        device = auto_select_torch_device()

    logging.info("Loading policy from checkpoint: %s", checkpoint_path)
    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint_path)
    policy_cfg.device = str(device)
    policy_cfg.pretrained_path = checkpoint_path
    policy_cls = get_policy_class(policy_cfg.type)
    policy = policy_cls.from_pretrained(pretrained_name_or_path=checkpoint_path, config=policy_cfg)
    policy.to(device)
    policy.eval()

    logging.info("Loading pre/post processors from checkpoint")
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=policy_cfg, pretrained_path=checkpoint_path)

    logging.info("Loading train config and dataset")
    train_cfg = TrainPipelineConfig.from_pretrained(checkpoint_path)
    if args.dataset_root is not None:
        train_cfg.dataset.root = args.dataset_root
    if args.dataset_repo_id is not None:
        train_cfg.dataset.repo_id = args.dataset_repo_id

    has_file_start = args.data_file_start is not None
    has_file_end = args.data_file_end is not None
    has_chunk = args.data_chunk_index is not None

    if has_file_start or has_file_end or has_chunk:
        if not (has_file_start and has_file_end and has_chunk):
            raise ValueError(
                "data file filter requires all of --data-chunk-index, --data-file-start, --data-file-end"
            )

        train_cfg.dataset.episodes = _select_episodes_by_data_file_range(
            repo_id=train_cfg.dataset.repo_id,
            root=train_cfg.dataset.root,
            revision=train_cfg.dataset.revision,
            chunk_index=args.data_chunk_index,
            file_start=args.data_file_start,
            file_end=args.data_file_end,
        )
        logging.info(
            "Applying data file filter: chunk=%d file=[%d,%d], selected_episodes=%d",
            args.data_chunk_index,
            args.data_file_start,
            args.data_file_end,
            len(train_cfg.dataset.episodes),
        )

    dataset = make_dataset(train_cfg)

    tokenizer_step = _find_tokenizer_step(preprocessor)
    tokenizer = _find_tokenizer(preprocessor)
    logging.info(
        "Tokenizer settings: max_length=%d truncation=%s padding=%s padding_side=%s",
        tokenizer_step.max_length,
        tokenizer_step.truncation,
        tokenizer_step.padding,
        tokenizer_step.padding_side,
    )

    # Cache constants that the prefill loop reuses across all samples.
    tail_token_ids = _resolve_tail_token_ids(tokenizer, device=device)
    semicolon_token_id = _resolve_semicolon_token_id(tokenizer)
    logging.info(
        "Tail token ids for '\\nAction: ': %s ; semicolon token id: %d",
        tail_token_ids[0].tolist(),
        semicolon_token_id,
    )

    run_indices = _select_indices(
        dataset_len=len(dataset),
        sample_index=args.sample_index,
        start_index=args.start_index,
        num_samples=args.num_samples,
    )

    logging.info("Device: %s", device)
    logging.info("Dataset: repo_id=%s root=%s len=%d", train_cfg.dataset.repo_id, train_cfg.dataset.root, len(dataset))
    logging.info("Running indices: %s", run_indices)

    for sample_idx in run_indices:
        sample = dataset[sample_idx]

        if "task" not in sample:
            raise KeyError("Dataset sample is missing 'task'.")
        if OBS_STATE not in sample:
            raise KeyError(f"Dataset sample is missing '{OBS_STATE}'.")
        if ACTION not in sample:
            raise KeyError(f"Dataset sample is missing '{ACTION}'.")
        if "subtask" not in sample:
            raise KeyError("Dataset sample is missing 'subtask'.")

        gt_subtask_raw = str(sample["subtask"])
        gt_subtask_clean = _clean_text(gt_subtask_raw)

        sample_for_prefix = dict(sample)
        sample_for_prefix.pop("subtask", None)
        processed_prefix_batch = preprocessor(sample_for_prefix)

        normalized_state = processed_prefix_batch[OBS_STATE]
        prefix_prompt = _build_subtask_prefix_prompt(
            task=str(sample["task"]),
            normalized_state=normalized_state,
            max_state_dim=policy.config.max_state_dim,
        )
        prefix_prompt_token_length = _count_prompt_tokens(tokenizer, prefix_prompt)

        # Tokenize the prefix once for the prefill path (no padding / truncation: prefill
        # walks the model layer-by-layer and is not bounded by tokenizer_max_length).
        prefix_tokenized = tokenizer(
            prefix_prompt, return_tensors="pt", padding=False, truncation=False
        )
        prefix_token_ids = prefix_tokenized["input_ids"].to(device=device, dtype=torch.long)
        prefix_masks = prefix_tokenized["attention_mask"].to(device=device, dtype=torch.bool)

        images, img_masks = policy._preprocess_images(processed_prefix_batch)

        with torch.inference_mode():
            result = _prefill_subtask_inference(
                policy=policy,
                tokenizer=tokenizer,
                images=images,
                img_masks=img_masks,
                prefix_token_ids=prefix_token_ids,
                prefix_masks=prefix_masks,
                tail_token_ids=tail_token_ids,
                semicolon_token_id=semicolon_token_id,
                max_subtask_tokens=args.max_subtask_tokens,
            )

            pred_action = _denoise_actions_with_cache(
                policy=policy,
                past_key_values=result["past_key_values"],
                cumulative_pad_mask=result["cumulative_pad_mask"],
            )
            pred_action = postprocessor(pred_action)

        pred_subtask_raw = result["raw_subtask"]
        pred_subtask_clean = result["clean_subtask"]
        pred_subtask_ids = result["generated_ids"]
        pred_subtask_stop_reason = result["stop_reason"]
        pred_subtask_used_special_fallback = result["used_special_fallback"]

        # Equivalent prompt string the model effectively "saw" via the KV cache.
        action_prompt_equivalent = _build_action_prompt(
            task=str(sample["task"]),
            normalized_state=processed_prefix_batch[OBS_STATE],
            max_state_dim=policy.config.max_state_dim,
            subtask=pred_subtask_clean,
        )
        action_prompt_token_length = _count_prompt_tokens(tokenizer, action_prompt_equivalent)

        pred_action_np = _to_numpy(pred_action.squeeze(0))
        gt_action_np = _to_numpy(sample[ACTION])
        action_l1, action_mse = _compute_action_metrics(pred_action_np, gt_action_np)

        episode_index = _to_int(sample.get("episode_index"))
        frame_index = _to_int(sample.get("index"))
        subtask_match = pred_subtask_clean == gt_subtask_clean

        print("=" * 120)
        print(f"sample_index: {sample_idx}")
        print(f"episode_index: {episode_index}")
        print(f"frame_index: {frame_index}")
        print(f"checkpoint_path: {checkpoint_path}")
        print(f"inference_path: prefill+kv_cache")
        print(f"tokenizer_max_length: {tokenizer_step.max_length}")
        print(f"subtask_prefix_prompt_token_length: {prefix_prompt_token_length}")
        print("prefix_prompt_for_subtask:")
        print(prefix_prompt)
        print(f"pred_subtask_raw: {pred_subtask_raw}")
        print(f"pred_subtask_raw_repr: {repr(pred_subtask_raw)}")
        print(f"pred_subtask_clean: {pred_subtask_clean}")
        print(f"pred_subtask_token_ids: {pred_subtask_ids}")
        print(f"pred_subtask_stop_reason: {pred_subtask_stop_reason}")
        print(f"pred_subtask_used_special_fallback: {pred_subtask_used_special_fallback}")
        print(f"gt_subtask_raw: {gt_subtask_raw}")
        print(f"gt_subtask_clean: {gt_subtask_clean}")
        print(f"subtask_exact_match_clean: {subtask_match}")
        print(f"action_prompt_token_length: {action_prompt_token_length}")
        print(f"prefill_total_cached_length: {result['cached_len']}")
        print("action_prompt_equivalent (what the model saw via KV cache):")
        print(action_prompt_equivalent)
        print(f"pred_action_shape: {pred_action_np.shape}")
        print(f"gt_action_shape: {gt_action_np.shape}")
        print(f"action_l1_mean: {action_l1:.8f}")
        print(f"action_mse: {action_mse:.8f}")
        print("pred_action_chunk:")
        print(pred_action_np)
        print("gt_action_chunk:")
        print(gt_action_np)


def main():
    register_third_party_plugins()
    args = parse_args()
    run_subtask_inference(args)


if __name__ == "__main__":
    main()
