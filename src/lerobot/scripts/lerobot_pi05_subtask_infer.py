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
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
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
    state_str = _build_state_str(normalized_state, max_state_dim)
    cleaned_task = _clean_text(task)
    return f"Task: {cleaned_task}, State: {state_str}, Subtask: "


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


def _decode_visible_prompt(tokenizer, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> str:
    if input_ids.ndim == 2:
        input_ids = input_ids[0]
    if attention_mask.ndim == 2:
        attention_mask = attention_mask[0]

    visible_ids = input_ids[attention_mask.to(dtype=torch.bool)].detach().cpu().tolist()
    return tokenizer.decode(visible_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def _next_token_logits(
    policy,
    images,
    img_masks,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    masks = attention_mask.to(dtype=torch.bool)

    # Match train-time prefix-lm behavior for subtask CE:
    # prompt part stays bidirectional, generated subtask part is causal.
    subtask_loss_mask = torch.zeros_like(masks, dtype=torch.bool)
    if input_ids.shape[1] > prompt_len:
        subtask_loss_mask[:, prompt_len:] = True

    prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
        images,
        img_masks,
        input_ids,
        masks,
        subtask_loss_mask=subtask_loss_mask,
    )

    att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    att_2d_masks_4d = policy.model._prepare_attention_masks_4d(att_2d_masks)

    # Keep inference path consistent with PI05Policy.sample_actions: force eager
    # attention to avoid SDPA bias dtype mismatch when model runs in bf16.
    policy.model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    att_2d_masks_4d = att_2d_masks_4d.to(dtype=prefix_embs.dtype)

    (prefix_out, _), _ = policy.model.paligemma_with_expert.forward(
        attention_mask=att_2d_masks_4d,
        position_ids=position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=False,
    )

    lang_hidden = prefix_out[:, -input_ids.shape[1] :, :]
    last_pos = masks.to(torch.long).sum(dim=1) - 1
    batch_idx = torch.arange(lang_hidden.shape[0], device=lang_hidden.device)
    last_hidden = lang_hidden[batch_idx, last_pos]

    lm_head = policy.model.paligemma_with_expert.paligemma.lm_head
    return lm_head(last_hidden)


def _generate_subtask_from_prefix(
    policy,
    tokenizer,
    processed_prefix_batch: dict[str, Any],
    prefix_prompt: str,
    max_subtask_tokens: int,
) -> tuple[str, str, list[int], str, bool]:
    device = next(policy.parameters()).device

    tokenized = tokenizer(
        prefix_prompt,
        return_tensors="pt",
        padding=False,
        truncation=False,
    )
    input_ids = tokenized["input_ids"].to(device=device)
    attention_mask = tokenized["attention_mask"].to(device=device, dtype=torch.bool)
    prompt_len = input_ids.shape[1]

    images, img_masks = policy._preprocess_images(processed_prefix_batch)

    generated_ids: list[int] = []
    all_special_ids = set(tokenizer.all_special_ids)
    eos_token_id = tokenizer.eos_token_id
    stop_reason = "max_subtask_tokens"
    used_special_fallback = False

    for _ in range(max_subtask_tokens):
        logits = _next_token_logits(
            policy,
            images,
            img_masks,
            input_ids,
            attention_mask,
            prompt_len=prompt_len,
        )
        next_id = int(torch.argmax(logits, dim=-1).item())
        if next_id in all_special_ids:
            # Fallback: pick the best non-special token instead of stopping
            # immediately on a special token. This helps diagnose whether the
            # model has meaningful non-special alternatives.
            alt_logits = logits.clone()
            vocab_size = alt_logits.shape[-1]
            valid_special_ids = [sid for sid in all_special_ids if 0 <= sid < vocab_size]
            if valid_special_ids:
                alt_logits[:, valid_special_ids] = torch.finfo(alt_logits.dtype).min
            alt_id = int(torch.argmax(alt_logits, dim=-1).item())
            if alt_id not in all_special_ids:
                next_id = alt_id
                used_special_fallback = True

        generated_ids.append(next_id)

        next_token = torch.tensor([[next_id]], dtype=input_ids.dtype, device=device)
        input_ids = torch.cat([input_ids, next_token], dim=1)
        next_mask = torch.ones((1, 1), dtype=torch.bool, device=device)
        attention_mask = torch.cat([attention_mask, next_mask], dim=1)

        visible_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        if ";" in visible_text:
            stop_reason = "semicolon"
            break
        if eos_token_id is not None and next_id == eos_token_id:
            stop_reason = "eos_token"
            break
        if next_id in all_special_ids:
            stop_reason = "special_token"
            break

    # Keep raw text unstripped for debugging; this can reveal outputs like "\n".
    raw_subtask = tokenizer.decode(generated_ids, skip_special_tokens=True)
    if ";" in raw_subtask:
        clean_subtask = raw_subtask.split(";", 1)[0]
    else:
        clean_subtask = raw_subtask
    clean_subtask = clean_subtask.strip()
    return raw_subtask, clean_subtask, generated_ids, stop_reason, used_special_fallback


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

        with torch.inference_mode():
            (
                pred_subtask_raw,
                pred_subtask_clean,
                pred_subtask_ids,
                pred_subtask_stop_reason,
                pred_subtask_used_special_fallback,
            ) = _generate_subtask_from_prefix(
                policy=policy,
                tokenizer=tokenizer,
                processed_prefix_batch=processed_prefix_batch,
                prefix_prompt=prefix_prompt,
                max_subtask_tokens=args.max_subtask_tokens,
            )

            sample_for_action = dict(sample)
            sample_for_action["subtask"] = pred_subtask_clean
            processed_action_batch = preprocessor(sample_for_action)
            action_prompt = _build_action_prompt(
                task=str(sample["task"]),
                normalized_state=processed_action_batch[OBS_STATE],
                max_state_dim=policy.config.max_state_dim,
                subtask=pred_subtask_clean,
            )
            action_prompt_token_length_before_truncation = _count_prompt_tokens(tokenizer, action_prompt)
            action_prompt_token_length_after_truncation = int(
                processed_action_batch[OBS_LANGUAGE_ATTENTION_MASK].sum().item()
            )
            action_prompt_sent_to_model = _decode_visible_prompt(
                tokenizer,
                processed_action_batch[OBS_LANGUAGE_TOKENS],
                processed_action_batch[OBS_LANGUAGE_ATTENTION_MASK],
            )
            pred_action = policy.predict_action_chunk(processed_action_batch)
            pred_action = postprocessor(pred_action)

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
        print(f"tokenizer_max_length: {tokenizer_step.max_length}")
        print(f"tokenizer_truncation_enabled: {tokenizer_step.truncation}")
        print(f"subtask_prefix_prompt_token_length_before_truncation: {prefix_prompt_token_length}")
        print(f"subtask_prefix_prompt_exceeds_tokenizer_limit: {prefix_prompt_token_length > tokenizer_step.max_length}")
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
        print(f"action_prompt_token_length_before_truncation: {action_prompt_token_length_before_truncation}")
        print(f"action_prompt_token_length_after_truncation: {action_prompt_token_length_after_truncation}")
        print(
            "action_prompt_was_truncated: "
            f"{action_prompt_token_length_before_truncation > action_prompt_token_length_after_truncation}"
        )
        print("action_prompt_before_truncation:")
        print(action_prompt)
        print("action_prompt_sent_to_model:")
        print(action_prompt_sent_to_model)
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
