#!/usr/bin/env python

from __future__ import annotations

import builtins
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import CONFIG_NAME, SAFETENSORS_SINGLE_FILE
from huggingface_hub.errors import HfHubHTTPError
from torch import Tensor

if TYPE_CHECKING:
    from lerobot.configs.value_train import ValueTargetsConfig

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pretrained import ActionSelectKwargs, PreTrainedPolicy
from lerobot.utils.constants import ACTION
from lerobot.datasets.trajectory_typed_dataset import TRAJECTORY_TYPE_FIELD
from lerobot.utils.recording_annotations import EPISODE_FAILURE, EPISODE_SUCCESS, resolve_episode_success_label
from lerobot.values.rise.configuration_rise import RiseValueConfig
from lerobot.values.rise.processor_rise import (
    RISE_IMAGE_MASK_PREFIX,
    RISE_IMAGE_PREFIX,
    RISE_STATE_KEY,
    RISE_TOKENIZED_PROMPT_KEY,
    RISE_TOKENIZED_PROMPT_MASK_KEY,
)
from lerobot.values.rise.vendor_setup import ensure_openpi_value_path

RISE_FRAME_INDEX_KEY = "rise.frame_index"
RISE_FRAME_INDEX_PROGRESS_KEY = "rise.frame_index_progress"
RISE_EPISODE_LENGTH_KEY = "rise.episode_length"
RISE_IS_FAILURE_KEY = "rise.is_failure_data"
RISE_PROGRESS_LOSS_MASK_KEY = "rise.progress_loss_mask"
RISE_TD_LOSS_MASK_KEY = "rise.td_loss_mask"
TARGET_MODEL_FILE = "target_model.safetensors"

KNOWN_HF_REPO_ALIASES = {
    "pi05_base": "lerobot/pi05_base",
    "pi05_libero": "lerobot/pi05_libero",
}


def _normalize_hf_repo_id(model_id: str) -> str:
    if "/" not in model_id:
        return KNOWN_HF_REPO_ALIASES.get(model_id, model_id)
    return model_id


def _hf_download_kwargs(
    *,
    force_download: bool = False,
    resume_download: bool | None = None,
    proxies: dict | None = None,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
) -> dict[str, Any]:
    return {
        "force_download": force_download,
        "resume_download": resume_download,
        "proxies": proxies,
        "token": token,
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
        "revision": revision,
    }


def _read_checkpoint_type(
    pretrained_path: str | Path,
    *,
    force_download: bool = False,
    resume_download: bool | None = None,
    proxies: dict | None = None,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
) -> str | None:
    model_id = str(pretrained_path)
    local_path = Path(model_id)
    hub_kwargs = _hf_download_kwargs(
        force_download=force_download,
        resume_download=resume_download,
        proxies=proxies,
        token=token,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        revision=revision,
    )

    config_path = local_path / CONFIG_NAME
    if config_path.is_file():
        with open(config_path) as f:
            return json.load(f).get("type")

    if local_path.is_dir():
        return None

    repo_id = _normalize_hf_repo_id(model_id)
    try:
        config_file = hf_hub_download(repo_id=repo_id, filename=CONFIG_NAME, **hub_kwargs)
        with open(config_file) as f:
            return json.load(f).get("type")
    except (HfHubHTTPError, OSError, json.JSONDecodeError):
        return None


def is_rise_value_checkpoint(
    pretrained_path: str | Path,
    *,
    force_download: bool = False,
    resume_download: bool | None = None,
    proxies: dict | None = None,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
) -> bool:
    """Return True when the checkpoint stores a RISE value model (not e.g. pi05 policy weights)."""
    checkpoint_type = _read_checkpoint_type(
        pretrained_path,
        force_download=force_download,
        resume_download=resume_download,
        proxies=proxies,
        token=token,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        revision=revision,
    )
    return checkpoint_type == "rise"


def _resolve_rise_checkpoint_files(
    pretrained_name_or_path: str | Path,
    *,
    force_download: bool = False,
    resume_download: bool | None = None,
    proxies: dict | None = None,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
) -> tuple[Path, Path | None]:
    model_id = str(pretrained_name_or_path)
    local_path = Path(model_id)
    hub_kwargs = _hf_download_kwargs(
        force_download=force_download,
        resume_download=resume_download,
        proxies=proxies,
        token=token,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        revision=revision,
    )

    safetensors_path = local_path / SAFETENSORS_SINGLE_FILE
    pt_path = local_path / "model.pt"
    target_path = local_path / TARGET_MODEL_FILE

    if safetensors_path.is_file():
        return safetensors_path, target_path if target_path.is_file() else None
    if pt_path.is_file():
        return pt_path, None
    if local_path.is_dir() and any(local_path.glob("*.safetensors")):
        model_file = safetensors_path if safetensors_path.is_file() else next(local_path.glob("*.safetensors"))
        return model_file, target_path if target_path.is_file() else None

    repo_id = _normalize_hf_repo_id(model_id)
    logging.info("Downloading RISE checkpoint weights from Hugging Face Hub: %s", repo_id)
    try:
        model_file = Path(
            hf_hub_download(repo_id=repo_id, filename=SAFETENSORS_SINGLE_FILE, **hub_kwargs)
        )
    except HfHubHTTPError as e:
        raise FileNotFoundError(
            f"{SAFETENSORS_SINGLE_FILE} not found on the Hugging Face Hub in {repo_id}"
        ) from e

    target_file: Path | None = None
    try:
        target_file = Path(hf_hub_download(repo_id=repo_id, filename=TARGET_MODEL_FILE, **hub_kwargs))
    except HfHubHTTPError:
        target_file = None

    logging.info("Resolved RISE checkpoint model file: %s", model_file)
    return model_file, target_file


def _trajectory_types_from_batch(batch: dict[str, Any]) -> list[str]:
    if TRAJECTORY_TYPE_FIELD not in batch:
        raise ValueError(
            "Batch is missing 'trajectory_type'. RISE value training requires trajectory-typed datasets. "
            "Ensure the dataset has trajectory fields and is wrapped by TrajectoryTypedDataset."
        )
    raw = batch[TRAJECTORY_TYPE_FIELD]
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw]
    if isinstance(raw, Tensor):
        return [str(item) for item in raw.detach().cpu().tolist()]
    return [str(item) for item in np.asarray(raw).tolist()]


def _trajectory_loss_masks(
    trajectory_types: list[str],
    progress_types: set[str],
    td_types: set[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    progress_mask = [1.0 if t in progress_types else 0.0 for t in trajectory_types]
    td_mask = [1.0 if t in td_types else 0.0 for t in trajectory_types]
    return (
        torch.tensor(progress_mask, dtype=torch.float32),
        torch.tensor(td_mask, dtype=torch.float32),
    )


@dataclass
class EpisodeMeta:
    length: int
    is_failure: bool


class RiseValuePolicy(PreTrainedPolicy):
    config_class = RiseValueConfig
    name = "rise"

    def __init__(self, config: RiseValueConfig, **kwargs):
        super().__init__(config)
        ensure_openpi_value_path()
        from openpi_value.models_pytorch.pi0_pytorch import PI0Pytorch

        self.pi0 = PI0Pytorch(config.to_pi0_config())
        self._config_p_with_progress_loss = config.p_with_progress_loss
        self._td_learning = bool(config.value_TD_learning and config.with_value_head)
        if self._td_learning and config.td_start_step > 0:
            self._td_learning = False
            self.pi0.TD_learning = False

    def set_td_learning_active(self, active: bool) -> bool:
        """Enable or disable TD loss at runtime (used for progress-only curriculum warmup)."""
        if not (self.config.value_TD_learning and self.config.with_value_head):
            return False

        if active == self._td_learning:
            return self._td_learning

        if active:
            self._td_learning = True
            self.pi0.TD_learning = True
            self.pi0.p_with_progress_loss = self._config_p_with_progress_loss
            if getattr(self.pi0, "target_model", None) is None:
                self.pi0.init_target_model()
        else:
            self._td_learning = False
            self.pi0.TD_learning = False
            self.pi0.p_with_progress_loss = 1.0

        return self._td_learning

    @classmethod
    def from_pretrained(
        cls: builtins.type["RiseValuePolicy"],
        pretrained_name_or_path: str | Path,
        *,
        config: RiseValueConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        **kwargs,
    ):
        model_id = str(pretrained_name_or_path)
        if config is None:
            config = PreTrainedConfig.from_pretrained(
                pretrained_name_or_path,
                force_download=force_download,
                resume_download=resume_download,
                proxies=proxies,
                token=token,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                revision=revision,
            )
        if not isinstance(config, RiseValueConfig):
            raise ValueError(
                f"Checkpoint config must be type='rise', got {type(config).__name__}. "
                f"Path: {pretrained_name_or_path}"
            )
        cfg = config
        instance = cls(cfg, **kwargs)

        model_file, target_file = _resolve_rise_checkpoint_files(
            pretrained_name_or_path,
            force_download=force_download,
            resume_download=resume_download,
            proxies=proxies,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
        )

        if model_file.suffix == ".pt" or model_file.name == "model.pt":
            state = torch.load(model_file, map_location="cpu", weights_only=False)
            instance.pi0.load_state_dict(state, strict=False)
        else:
            safetensors.torch.load_model(instance.pi0, model_file, strict=False)

        if instance._td_learning or (
            target_file is not None and cfg.value_TD_learning and cfg.with_value_head
        ):
            if getattr(instance.pi0, "target_model", None) is None:
                instance.pi0.init_target_model()
            if target_file is not None:
                instance._td_learning = True
                instance.pi0.TD_learning = True

        target_model = getattr(instance.pi0, "target_model", None)
        if target_file is not None and target_model is not None:
            safetensors.torch.load_model(target_model, target_file, strict=False)

        return instance

    def reset(self):
        pass

    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: ActionSelectKwargs) -> Tensor:
        raise RuntimeError("RiseValuePolicy is a value model and does not support action prediction.")

    def select_action(self, batch: dict[str, Tensor], **kwargs: ActionSelectKwargs) -> Tensor:
        raise RuntimeError("RiseValuePolicy is a value model and does not support action selection.")

    def get_optim_params(self):
        return self.parameters()

    def _collect_rise_images(self, batch: dict[str, Any]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        images: dict[str, Tensor] = {}
        masks: dict[str, Tensor] = {}
        for key, value in batch.items():
            if key.startswith(RISE_IMAGE_PREFIX):
                rise_name = key.removeprefix(RISE_IMAGE_PREFIX)
                images[rise_name] = value if isinstance(value, Tensor) else torch.as_tensor(value)
            elif key.startswith(RISE_IMAGE_MASK_PREFIX):
                rise_name = key.removeprefix(RISE_IMAGE_MASK_PREFIX)
                masks[rise_name] = value if isinstance(value, Tensor) else torch.as_tensor(value)
        if not images:
            raise KeyError("No RISE image tensors found in batch after preprocessing.")
        for name in images:
            masks.setdefault(name, torch.ones(images[name].shape[0], dtype=torch.bool, device=images[name].device))
        return images, masks

    def _batch_to_observation_dict(self, batch: dict[str, Any]) -> dict[str, Any]:
        images, image_masks = self._collect_rise_images(batch)

        state = batch.get(RISE_STATE_KEY)
        if state is None:
            state = batch.get(self.config.state_feature)
        if state is None:
            raise KeyError(f"Missing state in batch (expected '{self.config.state_feature}').")
        if not isinstance(state, Tensor):
            state = torch.as_tensor(state, dtype=torch.float32)

        obs_dict: dict[str, Any] = {
            "image": images,
            "image_mask": {k: v.to(dtype=torch.bool) for k, v in image_masks.items()},
            "state": state,
            "tokenized_prompt": batch[RISE_TOKENIZED_PROMPT_KEY],
            "tokenized_prompt_mask": batch[RISE_TOKENIZED_PROMPT_MASK_KEY],
            "frame_index": batch.get(RISE_FRAME_INDEX_KEY),
            "frame_index_progress": batch.get(RISE_FRAME_INDEX_PROGRESS_KEY),
            "episode_length": batch.get(RISE_EPISODE_LENGTH_KEY),
            "is_failure_data": batch.get(RISE_IS_FAILURE_KEY),
            "progress_loss_mask": batch.get(RISE_PROGRESS_LOSS_MASK_KEY),
            "td_loss_mask": batch.get(RISE_TD_LOSS_MASK_KEY),
        }
        return obs_dict

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict]:
        ensure_openpi_value_path()
        from openpi_value.models.model import Observation

        observation = Observation.from_dict(self._batch_to_observation_dict(batch))
        actions = batch[self.config.action_key]
        if not isinstance(actions, Tensor):
            actions = torch.as_tensor(actions, dtype=torch.float32)
        if actions.ndim == 2:
            actions = actions.unsqueeze(1).expand(-1, self.config.action_horizon, -1)

        losses = self.pi0(observation, actions, return_loss_dict=True)
        if isinstance(losses, tuple):
            loss_tensor, aux = losses
        else:
            loss_tensor, aux = losses, {}

        if isinstance(loss_tensor, Tensor) and loss_tensor.ndim > 0:
            loss = loss_tensor.mean() if reduction == "mean" else loss_tensor.sum()
        else:
            loss = loss_tensor

        output_dict = {k: float(v.item()) if isinstance(v, Tensor) else float(v) for k, v in aux.items()}
        return loss, output_dict

    def update(self):
        if self._td_learning and hasattr(self.pi0, "update_target_network"):
            self.pi0.update_target_network()

    @torch.no_grad()
    def predict_value(self, batch: dict[str, Tensor]) -> Tensor:
        ensure_openpi_value_path()
        from openpi_value.models.model import Observation

        observation = Observation.from_dict(self._batch_to_observation_dict(batch))
        device = next(self.pi0.parameters()).device
        return self.pi0.sample_values(device=device, observation=observation).squeeze(-1)

    def build_training_raw_batch_hook(self, dataset, targets_cfg: "ValueTargetsConfig"):
        if len(dataset) == 0:
            raise ValueError("Dataset has no frames.")

        episodes_ds = dataset.meta.episodes.with_format(None)
        has_success = targets_cfg.success_field in episodes_ds.column_names
        episode_meta: dict[int, EpisodeMeta] = {}

        for i in range(len(episodes_ds)):
            ep_idx = int(episodes_ds["episode_index"][i])
            ep_length = int(episodes_ds["length"][i])
            explicit = episodes_ds[targets_cfg.success_field][i] if has_success else None
            resolved = resolve_episode_success_label(
                explicit,
                default_label=targets_cfg.default_success,
                require_label=True,
            )
            episode_meta[ep_idx] = EpisodeMeta(
                length=ep_length,
                is_failure=resolved == EPISODE_FAILURE,
            )

        progress_types = set(self.config.progress_trajectory_types)
        td_types = set(self.config.td_trajectory_types)

        def hook(batch: dict[str, Any], step: int) -> dict[str, Any]:
            del step
            frame_index = batch.get("frame_index")
            episode_index = batch.get("episode_index")
            if frame_index is None or episode_index is None:
                raise KeyError("Batch must contain 'frame_index' and 'episode_index' for RISE value training.")

            trajectory_types = _trajectory_types_from_batch(batch)
            progress_loss_mask, td_loss_mask = _trajectory_loss_masks(
                trajectory_types, progress_types, td_types
            )

            if not isinstance(frame_index, Tensor):
                frame_index = torch.as_tensor(frame_index)
            if not isinstance(episode_index, Tensor):
                episode_index = torch.as_tensor(episode_index)

            frame_index_f = frame_index.to(dtype=torch.float32)
            episode_length: list[float] = []
            is_failure: list[bool] = []
            frame_progress: list[float] = []

            for idx, ep in enumerate(episode_index.detach().cpu().tolist()):
                fi = float(frame_index_f[idx].item())
                meta = episode_meta[int(ep)]
                episode_length.append(float(meta.length))
                is_failure.append(meta.is_failure)
                progress = fi
                if meta.is_failure and self.config.suboptimal_progress_multiplier != 1.0:
                    progress = fi * self.config.suboptimal_progress_multiplier
                frame_progress.append(progress)

            batch[RISE_FRAME_INDEX_KEY] = frame_index_f
            batch[RISE_FRAME_INDEX_PROGRESS_KEY] = torch.tensor(frame_progress, dtype=torch.float32)
            batch[RISE_EPISODE_LENGTH_KEY] = torch.tensor(episode_length, dtype=torch.float32)
            batch[RISE_IS_FAILURE_KEY] = torch.tensor(is_failure, dtype=torch.bool)
            batch[RISE_PROGRESS_LOSS_MASK_KEY] = progress_loss_mask
            batch[RISE_TD_LOSS_MASK_KEY] = td_loss_mask

            return batch

        return hook

    def save_pretrained(self, save_directory: str | Path, **kwargs):
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        safetensors.torch.save_model(self.pi0, save_directory / "model.safetensors")
        if getattr(self.pi0, "target_model", None) is not None:
            safetensors.torch.save_model(self.pi0.target_model, save_directory / "target_model.safetensors")
        self.config.save_pretrained(save_directory)
