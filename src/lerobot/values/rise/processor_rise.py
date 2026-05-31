#!/usr/bin/env python

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    DeviceProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RenameObservationsProcessorStep,
)
from lerobot.processor.converters import (
    batch_to_transition,
    policy_action_to_transition,
    transition_to_batch,
    transition_to_policy_action,
)
from lerobot.processor.core import EnvTransition, TransitionKey
from lerobot.utils.constants import ACTION, OBS_STATE, POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME
from lerobot.values.rise.configuration_rise import RiseValueConfig
from lerobot.values.rise.vendor_setup import ensure_openpi_value_path

RISE_TOKENIZED_PROMPT_KEY = "rise.tokenized_prompt"
RISE_TOKENIZED_PROMPT_MASK_KEY = "rise.tokenized_prompt_mask"
RISE_STATE_KEY = "rise.state"
RISE_IMAGE_PREFIX = "rise.image."
RISE_IMAGE_MASK_PREFIX = "rise.image_mask."


def rise_batch_to_transition(batch: dict[str, Any]) -> EnvTransition:
    """Convert batch to transition while preserving top-level ``rise.*`` metadata keys."""
    transition = batch_to_transition(batch)
    observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
    for key, value in batch.items():
        if key.startswith("rise."):
            observation[key] = value
    transition[TransitionKey.OBSERVATION] = observation
    return transition


def _rise_camera_stem(dataset_key: str, camera_rename_map: dict[str, str]) -> str:
    stem = dataset_key
    if stem.startswith("observation.images."):
        stem = stem.removeprefix("observation.images.")
    return camera_rename_map.get(stem, camera_rename_map.get(dataset_key, stem))


def _load_rise_norm_stats(path: str | None) -> dict[str, Any] | None:
    if path is None:
        return None
    ensure_openpi_value_path()
    from openpi_value.shared import normalize as rise_normalize

    return rise_normalize.load(path)


def _stats_value_to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _pad_or_truncate_stats_array(array: np.ndarray | None, dim: int) -> np.ndarray | None:
    if array is None:
        return None
    array = np.asarray(array, dtype=np.float32)
    if array.shape[-1] >= dim:
        return array[..., :dim]
    pad_width = [(0, 0)] * (array.ndim - 1) + [(0, dim - array.shape[-1])]
    return np.pad(array, pad_width, mode="constant")


def _lerobot_feature_stats_to_norm_stats(feature_stats: dict[str, Any], dim: int, feature_key: str):
    ensure_openpi_value_path()
    from openpi_value.shared.normalize import NormStats

    q01 = feature_stats.get("q01")
    q99 = feature_stats.get("q99")
    if q01 is None or q99 is None:
        raise ValueError(
            f"Dataset stats for '{feature_key}' are missing q01/q99 quantiles required by RISE. "
            "Run augment_dataset_quantile_stats.py on the dataset or provide --value.norm_stats_path."
        )

    mean = _pad_or_truncate_stats_array(_stats_value_to_numpy(feature_stats.get("mean")), dim)
    std = _pad_or_truncate_stats_array(_stats_value_to_numpy(feature_stats.get("std")), dim)
    q01_arr = _pad_or_truncate_stats_array(_stats_value_to_numpy(q01), dim)
    q99_arr = _pad_or_truncate_stats_array(_stats_value_to_numpy(q99), dim)
    if mean is None or std is None or q01_arr is None or q99_arr is None:
        raise ValueError(f"Dataset stats for '{feature_key}' are incomplete.")
    return NormStats(mean=mean, std=std, q01=q01_arr, q99=q99_arr)


def _dataset_stats_to_rise_norm_stats(
    dataset_stats: dict[str, dict[str, Any]],
    *,
    state_feature: str,
    action_key: str,
    action_dim: int,
) -> dict[str, Any]:
    if state_feature not in dataset_stats:
        raise ValueError(
            f"Dataset stats are missing '{state_feature}'. "
            "Ensure the dataset meta/stats.json includes observation.state statistics."
        )
    if action_key not in dataset_stats:
        raise ValueError(
            f"Dataset stats are missing '{action_key}'. "
            "Ensure the dataset meta/stats.json includes action statistics."
        )

    return {
        "state": _lerobot_feature_stats_to_norm_stats(dataset_stats[state_feature], action_dim, state_feature),
        "actions": _lerobot_feature_stats_to_norm_stats(dataset_stats[action_key], action_dim, action_key),
    }


def resolve_rise_norm_stats(
    config: RiseValueConfig,
    dataset_stats: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Resolve RISE normalization stats, preferring ``config.norm_stats_path`` over dataset stats."""
    if config.norm_stats_path is not None:
        return _load_rise_norm_stats(config.norm_stats_path)
    if dataset_stats is not None:
        return _dataset_stats_to_rise_norm_stats(
            dataset_stats,
            state_feature=config.state_feature,
            action_key=config.action_key,
            action_dim=config.action_dim,
        )
    return None


def _pad_last_dim(vector: Tensor, new_dim: int) -> Tensor:
    if vector.shape[-1] >= new_dim:
        return vector[..., :new_dim]
    pad = new_dim - vector.shape[-1]
    return torch.nn.functional.pad(vector, (0, pad))


def _pad_state_np(vector: np.ndarray, max_state_dim: int) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape[-1] >= max_state_dim:
        return vector[..., :max_state_dim]
    pad_width = [(0, 0)] * (vector.ndim - 1) + [(0, max_state_dim - vector.shape[-1])]
    return np.pad(vector, pad_width, mode="constant")


def _normalize_rise_state_np(state: np.ndarray, stats: Any) -> np.ndarray:
    q01 = np.asarray(stats.q01)[..., : state.shape[-1]]
    q99 = np.asarray(stats.q99)[..., : state.shape[-1]]
    return (state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def normalize_rise_state_np(
    state: np.ndarray,
    norm_stats: dict[str, Any],
    *,
    max_state_dim: int,
) -> np.ndarray:
    """Quantile-normalize and pad state the same way as ``RiseQuantileNormalizeProcessorStep``."""
    state_np = _pad_state_np(np.asarray(state, dtype=np.float32), max_state_dim)
    if "state" not in norm_stats:
        return state_np
    return _normalize_rise_state_np(state_np, norm_stats["state"])


def select_state_for_rise_prompt(state: np.ndarray, *, time_index: int = 0) -> np.ndarray:
    """Select the 1D state vector encoded into the Pi0.5 language prompt."""
    arr = np.asarray(state, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr[time_index]
    raise ValueError(f"Unsupported state rank for RISE prompt: {arr.ndim}")


def _clean_rise_task_text(task: str) -> str:
    return task.strip().replace("_", " ").replace("\n", " ")


def build_rise_task_only_prompt(task: str) -> str:
    """Build task-only prompt text (matches PaligemmaTokenizer with state=None)."""
    return _clean_rise_task_text(task)


def build_rise_pi05_full_prompt(task: str, state: np.ndarray, *, max_state_dim: int) -> str:
    """Build the Pi0.5 text prompt used by RISE value training."""
    state = select_state_for_rise_prompt(state)
    state = _pad_state_np(state, max_state_dim)
    discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
    state_str = " ".join(map(str, discretized_state.tolist()))
    cleaned_text = _clean_rise_task_text(task)
    return f"Task: {cleaned_text}, State: {state_str};\nAction: "


@dataclass
class RisePromptTokenInfo:
    full_prompt: str
    raw_token_len: int
    final_token_len: int
    was_truncated: bool
    was_padded: bool
    tokens: np.ndarray
    mask: np.ndarray


def inspect_rise_prompt_tokenization(
    task: str,
    state: np.ndarray | None,
    *,
    max_state_dim: int,
    tokenizer_max_length: int,
    include_state_in_prompt: bool = True,
) -> RisePromptTokenInfo:
    """Tokenize a RISE prompt and report pre/post token lengths."""
    ensure_openpi_value_path()
    from openpi_value.models.tokenizer import PaligemmaTokenizer

    if include_state_in_prompt:
        if state is None:
            raise ValueError("state is required when include_state_in_prompt=True.")
        state = select_state_for_rise_prompt(state)
        state = _pad_state_np(state, max_state_dim)
        full_prompt = build_rise_pi05_full_prompt(task, state, max_state_dim=max_state_dim)
        tokenize_state = state
    else:
        full_prompt = build_rise_task_only_prompt(task)
        tokenize_state = None

    tokenizer = PaligemmaTokenizer(max_len=tokenizer_max_length)
    raw_token_len = len(tokenizer._tokenizer.encode(full_prompt, add_bos=True))
    tokens, mask = tokenizer.tokenize(task, state=tokenize_state)
    final_token_len = int(np.sum(mask))
    was_truncated = raw_token_len > tokenizer_max_length
    was_padded = raw_token_len < tokenizer_max_length
    return RisePromptTokenInfo(
        full_prompt=full_prompt,
        raw_token_len=raw_token_len,
        final_token_len=final_token_len,
        was_truncated=was_truncated,
        was_padded=was_padded,
        tokens=tokens,
        mask=mask,
    )


def tokenize_rise_prompt(
    task: str,
    state: np.ndarray | None,
    *,
    max_state_dim: int,
    tokenizer_max_length: int,
    include_state_in_prompt: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    info = inspect_rise_prompt_tokenization(
        task,
        state,
        max_state_dim=max_state_dim,
        tokenizer_max_length=tokenizer_max_length,
        include_state_in_prompt=include_state_in_prompt,
    )
    return info.tokens, info.mask


def tokenize_rise_pi05_prompt(
    task: str,
    state: np.ndarray,
    *,
    max_state_dim: int,
    tokenizer_max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible alias for Pi0.5 Task+State prompt tokenization."""
    return tokenize_rise_prompt(
        task,
        state,
        max_state_dim=max_state_dim,
        tokenizer_max_length=tokenizer_max_length,
        include_state_in_prompt=True,
    )


@ProcessorStepRegistry.register(name="rise_quantile_normalize")
@dataclass
class RiseQuantileNormalizeProcessorStep(ProcessorStep):
    norm_stats: dict[str, Any] | None
    state_feature: str
    action_key: str
    max_state_dim: int

    def _normalize(self, x: np.ndarray, stats) -> np.ndarray:
        q01 = np.asarray(stats.q01)[..., : x.shape[-1]]
        q99 = np.asarray(stats.q99)[..., : x.shape[-1]]
        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

    def _pad_last_dim(self, vector: np.ndarray) -> np.ndarray:
        if vector.shape[-1] >= self.max_state_dim:
            return vector[..., : self.max_state_dim]
        pad_width = [(0, 0)] * (vector.ndim - 1) + [(0, self.max_state_dim - vector.shape[-1])]
        return np.pad(vector, pad_width, mode="constant")

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
        action = transition.get(TransitionKey.ACTION)

        if self.norm_stats is None:
            transition[TransitionKey.OBSERVATION] = observation
            return transition

        if self.state_feature in observation and "state" in self.norm_stats:
            state = observation[self.state_feature]
            if isinstance(state, torch.Tensor):
                state_np = state.detach().cpu().numpy()
            else:
                state_np = np.asarray(state)
            state_np = self._pad_last_dim(state_np)
            state_np = self._normalize(state_np, self.norm_stats["state"])
            observation[self.state_feature] = torch.from_numpy(state_np).to(dtype=state.dtype if isinstance(state, torch.Tensor) else torch.float32)

        if action is not None and "actions" in self.norm_stats:
            act = action
            if isinstance(act, torch.Tensor):
                act_np = act.detach().cpu().numpy()
            else:
                act_np = np.asarray(act)
            if act_np.ndim == 2:
                act_np = act_np[:, np.newaxis, :]
            act_np = self._pad_last_dim(act_np)
            act_np = self._normalize(act_np, self.norm_stats["actions"])
            if act.ndim == 2:
                act_np = act_np.squeeze(1)
            transition[TransitionKey.ACTION] = torch.from_numpy(act_np).to(
                dtype=act.dtype if isinstance(act, torch.Tensor) else torch.float32
            )

        transition[TransitionKey.OBSERVATION] = observation
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@ProcessorStepRegistry.register(name="rise_prepare_prompt")
@dataclass
class RisePreparePromptProcessorStep(ProcessorStep):
    task_key: str
    state_feature: str
    max_state_dim: int
    tokenizer_max_length: int
    include_state_in_prompt: bool = True

    def get_config(self) -> dict[str, Any]:
        return {
            "task_key": self.task_key,
            "state_feature": self.state_feature,
            "max_state_dim": self.max_state_dim,
            "tokenizer_max_length": self.tokenizer_max_length,
            "include_state_in_prompt": self.include_state_in_prompt,
        }

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
        complementary = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA) or {})

        tasks_raw = complementary.get(self.task_key)
        if tasks_raw is None:
            raise KeyError(f"Missing task field '{self.task_key}' in complementary data.")
        if isinstance(tasks_raw, str):
            tasks = [tasks_raw]
        else:
            tasks = list(tasks_raw)

        state = None
        if self.include_state_in_prompt:
            if self.state_feature not in observation:
                raise KeyError(
                    f"Missing state feature '{self.state_feature}' while include_state_in_prompt=True."
                )
            state = observation[self.state_feature]
            if not isinstance(state, torch.Tensor):
                state = torch.as_tensor(state)
            if state.ndim == 1:
                state = state.unsqueeze(0)
            state = _pad_last_dim(state.detach().to(dtype=torch.float32, device="cpu"), self.max_state_dim)

        token_batches = []
        mask_batches = []
        for i, task in enumerate(tasks):
            state_i = None
            if self.include_state_in_prompt:
                state_i = select_state_for_rise_prompt(state[i].numpy())
            tokens, mask = tokenize_rise_prompt(
                task,
                state_i,
                max_state_dim=self.max_state_dim,
                tokenizer_max_length=self.tokenizer_max_length,
                include_state_in_prompt=self.include_state_in_prompt,
            )
            token_batches.append(tokens)
            mask_batches.append(mask)

        observation[RISE_TOKENIZED_PROMPT_KEY] = torch.tensor(np.stack(token_batches), dtype=torch.int64)
        observation[RISE_TOKENIZED_PROMPT_MASK_KEY] = torch.tensor(np.stack(mask_batches), dtype=torch.bool)

        transition[TransitionKey.OBSERVATION] = observation
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@ProcessorStepRegistry.register(name="rise_prepare_images")
@dataclass
class RisePrepareImagesProcessorStep(ProcessorStep):
    camera_features: list[str]
    camera_rename_map: dict[str, str]
    n_future: int

    @staticmethod
    def _to_bchw(img: Tensor) -> Tensor:
        if img.ndim == 5:
            # [B, T, C, H, W] or [B, T, H, W, C]
            if img.shape[2] in {1, 3}:
                return img
            if img.shape[-1] in {1, 3}:
                return img.permute(0, 1, 4, 2, 3)
            raise ValueError(f"Unsupported delta image shape {tuple(img.shape)}")
        if img.ndim != 4:
            raise ValueError(f"Expected image rank 4 or 5, got {tuple(img.shape)}")
        if img.shape[1] in {1, 3}:
            return img.unsqueeze(1)
        if img.shape[-1] in {1, 3}:
            return img.permute(0, 3, 1, 2).unsqueeze(1)
        raise ValueError(f"Unsupported image shape {tuple(img.shape)}")

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})

        for dataset_key in self.camera_features:
            if dataset_key not in observation:
                continue
            img = torch.as_tensor(observation[dataset_key]).detach()
            stack = self._to_bchw(img)
            bsize = stack.shape[0]
            rise_base = _rise_camera_stem(dataset_key, self.camera_rename_map)

            for t in range(stack.shape[1]):
                rise_key = f"{rise_base}_{t}_rgb"
                observation[f"{RISE_IMAGE_PREFIX}{rise_key}"] = stack[:, t].contiguous()
                pad_key = f"{dataset_key}_is_pad"
                if pad_key in observation and t < observation[pad_key].shape[-1]:
                    mask = ~observation[pad_key][:, t].bool()
                else:
                    mask = torch.ones(bsize, dtype=torch.bool)
                observation[f"{RISE_IMAGE_MASK_PREFIX}{rise_key}"] = mask

        transition[TransitionKey.OBSERVATION] = observation
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@ProcessorStepRegistry.register(name="rise_finalize_observation")
@dataclass
class RiseFinalizeObservationProcessorStep(ProcessorStep):
    state_feature: str

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
        if self.state_feature in observation:
            observation[RISE_STATE_KEY] = observation[self.state_feature]
        transition[TransitionKey.OBSERVATION] = observation
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def make_rise_pre_post_processors(
    config: RiseValueConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    rename_map: dict[str, str] | None = None,
) -> tuple[PolicyProcessorPipeline[dict[str, Any], dict[str, Any]], PolicyProcessorPipeline[PolicyAction, PolicyAction]]:
    del rename_map  # Kept for API compatibility; use config.dataset_rename_map.
    camera_features = list(config.camera_features)
    if not camera_features:
        camera_features = [k for k in (config.input_features or {}) if k.startswith("observation.images.")]

    norm_stats = resolve_rise_norm_stats(config, dataset_stats)

    input_steps: list[ProcessorStep] = [
        RenameObservationsProcessorStep(rename_map=dict(config.dataset_rename_map)),
        RiseQuantileNormalizeProcessorStep(
            norm_stats=norm_stats,
            state_feature=config.state_feature,
            action_key=config.action_key,
            max_state_dim=config.action_dim,
        ),
        RisePreparePromptProcessorStep(
            task_key=config.task_field,
            state_feature=config.state_feature,
            max_state_dim=config.action_dim,
            tokenizer_max_length=config.tokenizer_max_length,
            include_state_in_prompt=config.include_state_in_prompt,
        ),
        RisePrepareImagesProcessorStep(
            camera_features=camera_features,
            camera_rename_map=dict(config.camera_rename_map),
            n_future=config.n_future,
        ),
        RiseFinalizeObservationProcessorStep(state_feature=config.state_feature),
        DeviceProcessorStep(device=config.device),
    ]

    output_steps: list[ProcessorStep] = [DeviceProcessorStep(device="cpu")]

    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
            to_transition=rise_batch_to_transition,
            to_output=transition_to_batch,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )
