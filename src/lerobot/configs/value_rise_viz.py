#!/usr/bin/env python

from __future__ import annotations

import dataclasses
import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import draccus

from lerobot.configs.default import DatasetConfig
from lerobot.configs.parser import parse_arg
from lerobot.configs.value import (
    ValueInferenceCheckpointConfig,
    ValueInferenceRuntimeConfig,
    ValueInferenceVizConfig,
)
from lerobot.configs.value_train import ValueTargetsConfig
from lerobot.values.rise.configuration_rise import RiseValueConfig


@dataclass
class ValueRiseVizPipelineConfig:
    dataset: DatasetConfig
    inference: ValueInferenceCheckpointConfig = field(
        default_factory=lambda: ValueInferenceCheckpointConfig(checkpoint_path="")
    )
    runtime: ValueInferenceRuntimeConfig = field(default_factory=ValueInferenceRuntimeConfig)
    viz: ValueInferenceVizConfig = field(
        default_factory=lambda: ValueInferenceVizConfig(
            enable=True,
            show_indicator=False,
            stratified_by_trajectory_type=True,
        )
    )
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
    compute_progress_mae: bool = True
    compute_advantage: bool = True
    advantage_chunk_size: int = 50
    advantage_scaler: float = 1.0
    download_videos: bool = True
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
        self.viz.validate()

        # Draccus rebuilds nested ``viz`` from class defaults when any ``--viz.*`` CLI flag is set.
        viz_updates: dict[str, bool] = {}
        if parse_arg("viz.show_indicator") is None:
            viz_updates["show_indicator"] = False
        if parse_arg("viz.enable") is None:
            viz_updates["enable"] = True
        if parse_arg("viz.stratified_by_trajectory_type") is None:
            viz_updates["stratified_by_trajectory_type"] = True
        if parse_arg("viz.show_advantage") is None:
            viz_updates["show_advantage"] = True
        if viz_updates:
            self.viz = dataclasses.replace(self.viz, **viz_updates)

        if self.advantage_chunk_size <= 0:
            raise ValueError("'advantage_chunk_size' must be > 0.")

        if self.value.type != "rise":
            raise ValueError("lerobot_value_rise_viz requires '--value.type=rise'.")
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
            self.job_name = f"rise_value_viz_{repo_tag}"

        if self.output_dir is None:
            now = dt.datetime.now()
            out_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{self.job_name}"
            self.output_dir = Path("outputs/value_rise_viz") / out_dir

    def to_dict(self) -> dict[str, Any]:
        return draccus.encode(self)  # type: ignore[no-any-return]
