#!/usr/bin/env python

from dataclasses import dataclass, field
from pathlib import Path

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.datasets.trajectory_type import TRAJECTORY_AUTONOMOUS, TRAJECTORY_EXPERT, VALID_TRAJECTORY_TYPES
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_STATE

DEFAULT_RISE_CAMERA_RENAME = {
    "top_head": "base",
    "hand_left": "left_wrist",
    "hand_right": "right_wrist",
}


@PreTrainedConfig.register_subclass("rise")
@dataclass
class RiseValueConfig(PreTrainedConfig):
    """RISE π0.5 value model config (PI0Pytorch + value head)."""

    # Model architecture (RISE Pi0Config_Custom defaults for value_release)
    pi05: bool = True
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 200
    dtype: str = "bfloat16"

    with_value_head: bool = True
    loss_action_weight: float = 0.0
    loss_value_weight: float = 1.0
    loss_value_use_bce: bool = False
    loss_value_td_weight: float = 1.0
    exist_negative_progress: bool = True
    value_TD_learning: bool = True
    value_TD_TAU: float = 0.01
    value_gamma: float = 0.995
    value_terminal_window: int = 10
    value_failure_reward: float = -0.6
    value_success_reward: float = 1.0
    p_with_progress_loss: float = 1.0
    p_mask_ego_state: float = 1.0
    apply_blur_visual_aug: bool = True
    apply_shape_visual_aug: bool = False
    freeze_vision_encoder: bool = False
    freeze_language_model: bool = False
    freeze_vlm_backbone: bool = False

    n_future: int = 1
    suboptimal_progress_multiplier: float = 1.0
    # Training schedule: steps before enabling TD loss (0 = TD from start).
    td_start_step: int = 0

    # Loss masks by trajectory type
    progress_trajectory_types: list[str] = field(default_factory=lambda: [TRAJECTORY_EXPERT])
    td_trajectory_types: list[str] = field(
        default_factory=lambda: [TRAJECTORY_EXPERT, TRAJECTORY_AUTONOMOUS]
    )

    # Data / IO
    task_field: str = "task"
    # When False, language prompt uses task text only (RISE value_release style).
    include_state_in_prompt: bool = True
    state_feature: str = OBS_STATE
    action_key: str = ACTION
    camera_features: list[str] = field(default_factory=list)
    camera_rename_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_RISE_CAMERA_RENAME))
    dataset_rename_map: dict[str, str] = field(default_factory=dict)
    norm_stats_path: str | None = None
    tokenizer_max_length: int = 200

    # Training presets (RISE-like)
    optimizer_lr: float = 2.5e-5
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0
    optimizer_b1: float = 0.9
    optimizer_b2: float = 0.95
    optimizer_eps: float = 1e-8
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 100_000
    scheduler_decay_lr: float = 2.5e-6

    push_to_hub: bool = False

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.QUANTILES,
        }
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_future < 0:
            raise ValueError("'value.n_future' must be >= 0.")
        if self.td_start_step < 0:
            raise ValueError("'value.td_start_step' must be >= 0.")
        if self.action_horizon <= 0:
            raise ValueError("'value.action_horizon' must be > 0.")
        if self.norm_stats_path is not None:
            self.norm_stats_path = str(Path(self.norm_stats_path).expanduser())
        self._validate_trajectory_type_list("progress_trajectory_types", self.progress_trajectory_types)
        self._validate_trajectory_type_list("td_trajectory_types", self.td_trajectory_types)
        if self.freeze_vlm_backbone:
            object.__setattr__(self, "freeze_vision_encoder", True)
            object.__setattr__(self, "freeze_language_model", True)

    @staticmethod
    def _validate_trajectory_type_list(field_name: str, values: list[str]) -> None:
        if not values:
            raise ValueError(f"'value.{field_name}' must be a non-empty list.")
        invalid = set(values) - VALID_TRAJECTORY_TYPES
        if invalid:
            raise ValueError(
                f"Invalid entries in 'value.{field_name}': {sorted(invalid)}. "
                f"Allowed: {sorted(VALID_TRAJECTORY_TYPES)}."
            )

    def validate_features(self) -> None:
        return

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
            betas=(self.optimizer_b1, self.optimizer_b2),
            eps=self.optimizer_eps,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list[int] | None:
        if self.n_future <= 0:
            return [0]
        return list(range(self.n_future + 1))

    @property
    def action_delta_indices(self) -> list[int] | None:
        return list(range(self.action_horizon))

    @property
    def reward_delta_indices(self) -> None:
        return None

    def to_pi0_config(self):
        """Build a config object consumed by vendored PI0Pytorch."""
        from types import SimpleNamespace

        return SimpleNamespace(
            pi05=self.pi05,
            paligemma_variant=self.paligemma_variant,
            action_expert_variant=self.action_expert_variant,
            action_dim=self.action_dim,
            action_horizon=self.action_horizon,
            max_token_len=self.tokenizer_max_length,
            dtype=self.dtype,
            with_value_head=self.with_value_head,
            loss_action_weight=self.loss_action_weight,
            loss_value_weight=self.loss_value_weight,
            loss_value_use_bce=self.loss_value_use_bce,
            loss_value_td_weight=self.loss_value_td_weight,
            exist_negative_progress=self.exist_negative_progress,
            value_TD_learning=self.value_TD_learning,
            value_TD_TAU=self.value_TD_TAU,
            value_gamma=self.value_gamma,
            value_terminal_window=self.value_terminal_window,
            value_failure_reward=self.value_failure_reward,
            value_success_reward=self.value_success_reward,
            p_with_progress_loss=self.p_with_progress_loss,
            p_mask_ego_state=self.p_mask_ego_state,
            apply_blur_visual_aug=self.apply_blur_visual_aug,
            apply_shape_visual_aug=self.apply_shape_visual_aug,
            freeze_vision_encoder=self.freeze_vision_encoder,
            freeze_language_model=self.freeze_language_model,
            freeze_vlm_backbone=self.freeze_vlm_backbone,
        )
