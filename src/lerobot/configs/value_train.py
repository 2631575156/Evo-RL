#!/usr/bin/env python

import builtins
import datetime as dt
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import draccus
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from lerobot.configs import parser
from lerobot.configs.default import DatasetConfig, PeftConfig, WandBConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.optim import OptimizerConfig
from lerobot.optim.schedulers import LRSchedulerConfig
from lerobot.utils.hub import HubMixin
from lerobot.utils.recording_annotations import normalize_episode_success_label
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config

VALUE_TRAIN_CONFIG_NAME = "value_train_config.json"


RISE_TD_MODES = frozenset({"rise_td", "rise_progress_td"})
RISE_PROGRESS_MODES = frozenset({"rise_progress", "rise_progress_td"})


@dataclass
class ValueTargetsConfig:
    mode: Literal["pistar06", "rise_progress", "rise_td", "rise_progress_td"] = "pistar06"
    success_field: str = "episode_success"
    default_success: str = "failure"
    length_scale_quantile: float = 0.8
    c_fail_coef: float = 1.0
    target_field: str = "observation.value_target"
    progress_clip_min: float = -1.0
    progress_clip_max: float = 1.0
    progress_loss_weight: float = 1.0
    td_gamma: float = 0.995
    td_tau: float = 0.01
    td_terminal_window: int = 10
    td_success_reward: float = 1.0
    td_failure_reward: float = -0.6
    td_clip_min: float = -1.0
    td_clip_max: float = 1.0
    td_loss_weight: float = 1.0
    td_start_step: int = 0
    td_reward_field: str = "observation.td_reward"
    td_done_field: str = "observation.td_done"
    td_loss_weight_field: str = "observation.td_loss_weight"

    def validate(self) -> None:
        valid_modes = {"pistar06", "rise_progress", "rise_td", "rise_progress_td"}
        if self.mode not in valid_modes:
            raise ValueError(f"'targets.mode' must be one of {sorted(valid_modes)}.")
        if self.progress_clip_min >= self.progress_clip_max:
            raise ValueError("'targets.progress_clip_min' must be < 'targets.progress_clip_max'.")
        if self.td_clip_min >= self.td_clip_max:
            raise ValueError("'targets.td_clip_min' must be < 'targets.td_clip_max'.")
        if not 0.0 < self.td_gamma <= 1.0:
            raise ValueError("'targets.td_gamma' must be within (0, 1].")
        if not 0.0 < self.td_tau <= 1.0:
            raise ValueError("'targets.td_tau' must be within (0, 1].")
        if self.td_terminal_window < 0:
            raise ValueError("'targets.td_terminal_window' must be non-negative.")
        if self.td_loss_weight < 0:
            raise ValueError("'targets.td_loss_weight' must be non-negative.")
        if self.progress_loss_weight < 0:
            raise ValueError("'targets.progress_loss_weight' must be non-negative.")
        if self.td_start_step < 0:
            raise ValueError("'targets.td_start_step' must be non-negative.")
        if self.td_start_step > 0 and self.mode == "rise_td":
            raise ValueError(
                "'targets.td_start_step' > 0 is not supported for mode='rise_td' "
                "(no progress loss during warmup)."
            )
        if self.td_start_step > 0 and self.mode != "rise_progress_td":
            logging.warning(
                "targets.td_start_step=%d is only meaningful for mode='rise_progress_td'; "
                "current mode=%s.",
                self.td_start_step,
                self.mode,
            )
        for field_name in ("td_reward_field", "td_done_field", "td_loss_weight_field"):
            field_value = getattr(self, field_name)
            if not field_value.startswith("observation."):
                raise ValueError(f"'targets.{field_name}' must start with 'observation.'.")
        normalized_default = normalize_episode_success_label(self.default_success)
        if normalized_default is None:
            raise ValueError("'targets.default_success' must be either 'success' or 'failure'.")
        self.default_success = normalized_default

        if not self.success_field:
            raise ValueError("'targets.success_field' must be non-empty.")
        if not 0.0 < self.length_scale_quantile <= 1.0:
            raise ValueError("'targets.length_scale_quantile' must be within (0, 1].")
        if self.c_fail_coef < 0:
            raise ValueError("'targets.c_fail_coef' must be non-negative.")
        if not self.target_field.startswith("observation."):
            raise ValueError(
                "'targets.target_field' must start with 'observation.' to survive processor conversion."
            )


@dataclass
class ValueTrainPipelineConfig(HubMixin):
    dataset: DatasetConfig
    value: PreTrainedConfig | None = field(default_factory=Pistar06Config)
    env: Any | None = None

    output_dir: Path | None = None
    job_name: str | None = None
    resume: bool = False
    seed: int | None = 1000

    num_workers: int = 4
    batch_size: int = 64
    steps: int = 8_000
    log_freq: int = 200
    tolerance_s: float = 1e-4

    save_checkpoint: bool = True
    save_freq: int = 4_000

    use_value_training_preset: bool = True
    use_policy_training_preset: bool = field(init=False, default=True)

    optimizer: OptimizerConfig | None = None
    scheduler: LRSchedulerConfig | None = None

    targets: ValueTargetsConfig = field(default_factory=ValueTargetsConfig)
    wandb: WandBConfig = field(default_factory=WandBConfig)
    peft: PeftConfig | None = None

    rename_map: dict[str, str] = field(default_factory=dict)
    checkpoint_path: Path | None = field(init=False, default=None)

    @property
    def policy(self) -> PreTrainedConfig | None:
        return self.value

    def validate(self) -> None:
        value_path = parser.get_path_arg("value")
        if value_path:
            cli_overrides = parser.get_cli_overrides("value")
            self.value = PreTrainedConfig.from_pretrained(value_path, cli_overrides=cli_overrides)
            self.value.pretrained_path = Path(value_path)
        elif self.resume:
            config_path = parser.parse_arg("config_path")
            if not config_path:
                raise ValueError(
                    f"A config_path is expected when resuming. Please specify path to {VALUE_TRAIN_CONFIG_NAME}"
                )
            if not Path(config_path).resolve().exists():
                raise NotADirectoryError(
                    f"{config_path=} is expected to be a local path. Resuming from hub is not supported."
                )
            value_dir = Path(config_path).parent
            if self.value is not None:
                self.value.pretrained_path = value_dir
            self.checkpoint_path = value_dir.parent

        if self.value is None:
            raise ValueError("Value is not configured. Please specify a value config with `--value.type`.")
        if self.value.type != "pistar06":
            raise ValueError(
                f"Unsupported value type '{self.value.type}'. "
                "Current lerobot-value-train supports only '--value.type=pistar06'."
            )

        self.targets.validate()

        if self.targets.mode in RISE_PROGRESS_MODES and self.value is not None:
            if self.value.bin_max < 1.0:
                logging.warning(
                    "targets.mode=%s with value.bin_max=%s may clip expert progress targets "
                    "above bin_max. Consider setting --value.bin_min=-1.0 --value.bin_max=1.0.",
                    self.targets.mode,
                    self.value.bin_max,
                )

        if self.targets.mode in RISE_TD_MODES and self.value is not None:
            if self.value.bin_min > self.targets.td_clip_min or self.value.bin_max < self.targets.td_clip_max:
                logging.warning(
                    "targets.mode=%s with value.bin range [%.3f, %.3f] may clip TD targets "
                    "outside [%.3f, %.3f]. Consider setting --value.bin_min=-1.0 --value.bin_max=1.0.",
                    self.targets.mode,
                    self.value.bin_min,
                    self.value.bin_max,
                    self.targets.td_clip_min,
                    self.targets.td_clip_max,
                )
            if isinstance(self.value, Pistar06Config):
                self.value._observation_delta_indices = [0, 1]

        if hasattr(self.value, "target_key"):
            self.value.target_key = self.targets.target_field

        if not self.job_name:
            self.job_name = f"{self.value.type}_value"

        if not self.resume and isinstance(self.output_dir, Path) and self.output_dir.is_dir():
            raise FileExistsError(
                f"Output directory {self.output_dir} already exists and resume is {self.resume}. "
                f"Please change your output directory so that {self.output_dir} is not overwritten."
            )
        elif not self.output_dir:
            now = dt.datetime.now()
            train_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{self.job_name}"
            self.output_dir = Path("outputs/value_train") / train_dir

        self.use_policy_training_preset = self.use_value_training_preset
        if not self.use_policy_training_preset and (self.optimizer is None or self.scheduler is None):
            raise ValueError("Optimizer and Scheduler must be set when value presets are not used.")
        elif self.use_policy_training_preset and not self.resume:
            self.optimizer = self.value.get_optimizer_preset()
            self.scheduler = self.value.get_scheduler_preset()

        if self.value.push_to_hub and not self.value.repo_id:
            raise ValueError(
                "'value.repo_id' argument missing. Please specify it to push the model to the hub."
            )

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["value"]

    def to_dict(self) -> dict[str, Any]:
        return draccus.encode(self)  # type: ignore[no-any-return]

    def _save_pretrained(self, save_directory: Path) -> None:
        with open(save_directory / VALUE_TRAIN_CONFIG_NAME, "w") as f, draccus.config_type("json"):
            draccus.dump(self, f, indent=4)

    @classmethod
    def from_pretrained(
        cls: builtins.type["ValueTrainPipelineConfig"],
        pretrained_name_or_path: str | Path,
        *,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict[Any, Any] | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        **kwargs: Any,
    ) -> "ValueTrainPipelineConfig":
        model_id = str(pretrained_name_or_path)
        config_file: str | None = None
        if Path(model_id).is_dir():
            if VALUE_TRAIN_CONFIG_NAME in os.listdir(model_id):
                config_file = os.path.join(model_id, VALUE_TRAIN_CONFIG_NAME)
            else:
                print(f"{VALUE_TRAIN_CONFIG_NAME} not found in {Path(model_id).resolve()}")
        elif Path(model_id).is_file():
            config_file = model_id
        else:
            try:
                config_file = hf_hub_download(
                    repo_id=model_id,
                    filename=VALUE_TRAIN_CONFIG_NAME,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    resume_download=resume_download,
                    token=token,
                    local_files_only=local_files_only,
                )
            except HfHubHTTPError as e:
                raise FileNotFoundError(
                    f"{VALUE_TRAIN_CONFIG_NAME} not found on the HuggingFace Hub in {model_id}"
                ) from e

        cli_args = kwargs.pop("cli_args", [])
        with draccus.config_type("json"):
            return draccus.parse(cls, config_file, args=cli_args)
