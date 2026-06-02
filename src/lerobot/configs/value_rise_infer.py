#!/usr/bin/env python

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import draccus

from lerobot.configs.default import DatasetConfig
from lerobot.configs.value import ValueInferenceCheckpointConfig, ValueInferenceRuntimeConfig
from lerobot.configs.value_train import ValueTargetsConfig
from lerobot.values.rise.configuration_rise import RiseValueConfig


@dataclass
class ValueRiseInferPipelineConfig:
    dataset: DatasetConfig
    inference: ValueInferenceCheckpointConfig = field(
        default_factory=lambda: ValueInferenceCheckpointConfig(checkpoint_path="")
    )
    runtime: ValueInferenceRuntimeConfig = field(default_factory=ValueInferenceRuntimeConfig)
    value: RiseValueConfig = field(default_factory=RiseValueConfig)
    targets: ValueTargetsConfig = field(default_factory=ValueTargetsConfig)

    output_dir: Path | None = None
    job_name: str | None = None
    seed: int | None = 1000
    rename_map: dict[str, str] = field(default_factory=dict)

    max_batches: int | None = None
    value_field: str = "complementary_info.value"
    advantage_field: str = "complementary_info.advantage"
    indicator_field: str = "complementary_info.acp_indicator"
    compute_advantage: bool = True
    advantage_chunk_size: int = 50
    advantage_scaler: float = 1.0
    compute_indicator: bool = True
    positive_ratio: float = 0.3
    force_intervention_positive: bool = True
    intervention_field: str = "complementary_info.is_intervention"
    task_index_field: str = "task_index"
    download_videos: bool = False
    tolerance_s: float = 1e-4

    @property
    def policy(self) -> RiseValueConfig:
        return self.value

    @property
    def batch_size(self) -> int:
        return self.runtime.batch_size

    @property
    def num_workers(self) -> int:
        return self.runtime.num_workers

    def validate(self) -> None:
        self.dataset.__post_init__()
        self.inference.validate()
        self.runtime.validate()

        if self.advantage_chunk_size <= 0:
            raise ValueError("'advantage_chunk_size' must be > 0.")
        if not 0.0 <= self.positive_ratio <= 1.0:
            raise ValueError("'positive_ratio' must be within [0, 1].")
        if not self.value_field:
            raise ValueError("'value_field' must be non-empty.")
        if self.compute_advantage and not self.advantage_field:
            raise ValueError("'advantage_field' must be non-empty when 'compute_advantage=true'.")
        if self.compute_indicator:
            if not self.indicator_field:
                raise ValueError("'indicator_field' must be non-empty when 'compute_indicator=true'.")
            if not self.task_index_field:
                raise ValueError("'task_index_field' must be non-empty when 'compute_indicator=true'.")
            if self.compute_advantage is False:
                raise ValueError("'compute_indicator=true' requires 'compute_advantage=true'.")

        if self.value.type != "rise":
            raise ValueError("lerobot_value_rise_infer requires '--value.type=rise'.")
        if self.value.norm_stats_path is not None and not Path(self.value.norm_stats_path).exists():
            raise FileNotFoundError(
                f"RISE norm stats not found at {self.value.norm_stats_path}. "
                "Run compute_rise_norm_stats.py first or omit --value.norm_stats_path "
                "to use dataset meta/stats.json."
            )
        self.targets.validate()
        if self.rename_map:
            merged = dict(self.value.dataset_rename_map)
            merged.update(self.rename_map)
            self.value.dataset_rename_map = merged

        if not self.job_name:
            repo_tag = self.dataset.repo_id.replace("/", "_")
            self.job_name = f"rise_value_infer_{repo_tag}"

        if self.output_dir is None:
            now = dt.datetime.now()
            out_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{self.job_name}"
            self.output_dir = Path("outputs/value_rise_infer") / out_dir

    def to_dict(self) -> dict[str, Any]:
        return draccus.encode(self)  # type: ignore[no-any-return]
