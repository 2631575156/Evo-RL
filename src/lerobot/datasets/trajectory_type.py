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

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.dataset as pa_ds

logger = logging.getLogger(__name__)

TRAJECTORY_EXPERT = "expert"
TRAJECTORY_INTERVENTION = "intervention"
TRAJECTORY_AUTONOMOUS = "autonomous"

VALID_TRAJECTORY_TYPES = {
    TRAJECTORY_EXPERT,
    TRAJECTORY_INTERVENTION,
    TRAJECTORY_AUTONOMOUS,
}

COLLECTOR_POLICY_ID_FIELD = "complementary_info.collector_policy_id"
IS_INTERVENTION_FIELD = "complementary_info.is_intervention"
EPISODE_INDEX_FIELD = "episode_index"
EXPERT_COLLECTOR_ID = "human"


def _to_float(value: Any) -> float:
    if isinstance(value, (list, tuple)):
        return _to_float(value[0]) if len(value) > 0 else 0.0
    if value is None:
        return 0.0
    return float(value)


def _normalize_collector_id(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return _normalize_collector_id(value[0]) if len(value) > 0 else ""
    if value is None:
        return ""
    return str(value).strip()


def classify_episode(*, all_collector_human: bool, has_intervention: bool) -> str:
    """Classify an episode trajectory from aggregated frame-level signals."""
    if all_collector_human:
        return TRAJECTORY_EXPERT
    if has_intervention:
        return TRAJECTORY_INTERVENTION
    return TRAJECTORY_AUTONOMOUS


def validate_trajectory_types(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    if len(values) == 0:
        raise ValueError("'trajectory_types' must be None or a non-empty list of trajectory labels.")
    invalid = sorted(set(values) - VALID_TRAJECTORY_TYPES)
    if invalid:
        raise ValueError(
            f"Invalid trajectory_types={values}. Allowed values: {sorted(VALID_TRAJECTORY_TYPES)}."
        )
    return list(dict.fromkeys(values))


def filter_episode_indices(
    episode_types: dict[int, str],
    allowed_types: list[str] | None,
) -> list[int] | None:
    """Return sorted episode indices whose trajectory type is in ``allowed_types``.

    When ``allowed_types`` is None, returns None to indicate no filtering should be applied.
    """
    if allowed_types is None:
        return None
    allowed = set(allowed_types)
    return sorted(ep_idx for ep_idx, traj_type in episode_types.items() if traj_type in allowed)


def resolve_episode_indices_to_use(
    *,
    episode_trajectory_types: dict[int, str],
    trajectory_types_filter: list[str] | None,
    episodes: list[int] | None,
) -> list[int] | None:
    """Resolve episode indices for sampling after optional trajectory-type filtering."""
    filtered = filter_episode_indices(episode_trajectory_types, trajectory_types_filter)
    if filtered is None:
        return episodes
    if episodes is None:
        return filtered
    allowed = set(filtered)
    return sorted(ep_idx for ep_idx in episodes if ep_idx in allowed)


def build_episode_trajectory_types(dataset_root: Path) -> dict[int, str]:
    """Scan frame parquet files and classify each episode trajectory."""
    data_dir = dataset_root / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset data directory not found: {data_dir}")

    data_dataset = pa_ds.dataset(data_dir, format="parquet")
    schema_names = set(data_dataset.schema.names)
    has_collector = COLLECTOR_POLICY_ID_FIELD in schema_names
    has_intervention = IS_INTERVENTION_FIELD in schema_names

    if not has_collector and not has_intervention:
        logger.warning(
            "Dataset at %s is missing both '%s' and '%s'. "
            "All episodes will be labeled as '%s'.",
            dataset_root,
            COLLECTOR_POLICY_ID_FIELD,
            IS_INTERVENTION_FIELD,
            TRAJECTORY_AUTONOMOUS,
        )
        if EPISODE_INDEX_FIELD not in schema_names:
            return {}
        table = data_dataset.to_table(columns=[EPISODE_INDEX_FIELD])
        episode_indices = table[EPISODE_INDEX_FIELD].to_pylist()
        return {int(ep_idx): TRAJECTORY_AUTONOMOUS for ep_idx in sorted(set(episode_indices))}

    columns = [EPISODE_INDEX_FIELD]
    if has_collector:
        columns.append(COLLECTOR_POLICY_ID_FIELD)
    if has_intervention:
        columns.append(IS_INTERVENTION_FIELD)

    table = data_dataset.to_table(columns=columns)
    episode_indices = table[EPISODE_INDEX_FIELD].to_pylist()
    collector_values = table[COLLECTOR_POLICY_ID_FIELD].to_pylist() if has_collector else [None] * len(
        episode_indices
    )
    intervention_values = table[IS_INTERVENTION_FIELD].to_pylist() if has_intervention else [0.0] * len(
        episode_indices
    )

    episode_stats: dict[int, dict[str, bool]] = defaultdict(
        lambda: {"all_collector_human": True, "has_intervention": False}
    )

    for ep_idx, collector_value, intervention_value in zip(
        episode_indices, collector_values, intervention_values, strict=True
    ):
        ep_idx = int(ep_idx)
        stats = episode_stats[ep_idx]

        if has_collector:
            collector_id = _normalize_collector_id(collector_value)
            if collector_id != EXPERT_COLLECTOR_ID:
                stats["all_collector_human"] = False

        if has_intervention and _to_float(intervention_value) > 0.5:
            stats["has_intervention"] = True

    episode_types: dict[int, str] = {}
    for ep_idx in sorted(episode_stats):
        stats = episode_stats[ep_idx]
        if not has_collector:
            stats["all_collector_human"] = False
        if not has_intervention:
            stats["has_intervention"] = False
        episode_types[ep_idx] = classify_episode(
            all_collector_human=stats["all_collector_human"],
            has_intervention=stats["has_intervention"],
        )

    return episode_types


def summarize_trajectory_types(
    episode_types: dict[int, str],
    *,
    episode_lengths: dict[int, int] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Summarize episode and frame counts per trajectory type."""
    summary: dict[str, dict[str, float | int]] = {
        traj_type: {"episodes": 0, "frames": 0} for traj_type in VALID_TRAJECTORY_TYPES
    }
    total_episodes = len(episode_types)
    total_frames = 0

    for ep_idx, traj_type in episode_types.items():
        summary[traj_type]["episodes"] = int(summary[traj_type]["episodes"]) + 1
        frame_count = int(episode_lengths.get(ep_idx, 0)) if episode_lengths is not None else 0
        summary[traj_type]["frames"] = int(summary[traj_type]["frames"]) + frame_count
        total_frames += frame_count

    for traj_type in VALID_TRAJECTORY_TYPES:
        ep_count = int(summary[traj_type]["episodes"])
        frame_count = int(summary[traj_type]["frames"])
        summary[traj_type]["episode_ratio"] = float(ep_count) / float(total_episodes) if total_episodes else 0.0
        summary[traj_type]["frame_ratio"] = float(frame_count) / float(total_frames) if total_frames else 0.0

    return summary


def dataset_has_trajectory_fields(features: dict[str, dict]) -> bool:
    return COLLECTOR_POLICY_ID_FIELD in features or IS_INTERVENTION_FIELD in features
