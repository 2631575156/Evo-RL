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

from collections.abc import Sequence
from typing import Any

import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.trajectory_type import (
    TRAJECTORY_AUTONOMOUS,
    build_episode_trajectory_types,
    resolve_episode_indices_to_use,
    validate_trajectory_types,
)

TRAJECTORY_TYPE_FIELD = "trajectory_type"


def resolve_sampler_episode_indices(dataset) -> list[int] | None:
    """Resolve episode indices for ``EpisodeAwareSampler`` on a dataset instance."""
    filtered = getattr(dataset, "filtered_episode_indices", None)
    if filtered is not None:
        return filtered
    return getattr(dataset, "episodes", None)


class TrajectoryTypedDataset(torch.utils.data.Dataset):
    """Dataset wrapper that classifies episodes and injects ``trajectory_type`` per frame."""

    def __init__(
        self,
        base_dataset: LeRobotDataset,
        trajectory_types_filter: Sequence[str] | None = None,
    ):
        self.base_dataset = base_dataset
        self.meta = base_dataset.meta
        self.root = base_dataset.root
        self.repo_id = base_dataset.repo_id
        self.episodes = base_dataset.episodes
        self.image_transforms = base_dataset.image_transforms
        self.delta_timestamps = base_dataset.delta_timestamps
        self.tolerance_s = base_dataset.tolerance_s
        self.revision = base_dataset.revision
        self.video_backend = base_dataset.video_backend
        self.features = base_dataset.features

        self.trajectory_types_filter = validate_trajectory_types(
            list(trajectory_types_filter) if trajectory_types_filter is not None else None
        )
        self.episode_trajectory_types = build_episode_trajectory_types(base_dataset.root)
        self.filtered_episode_indices = resolve_episode_indices_to_use(
            episode_trajectory_types=self.episode_trajectory_types,
            trajectory_types_filter=self.trajectory_types_filter,
            episodes=base_dataset.episodes,
        )

    @property
    def is_filtered(self) -> bool:
        return self.trajectory_types_filter is not None

    @property
    def hf_dataset(self):
        """Delegate to the wrapped LeRobotDataset (read/write for viz / infer columns)."""
        return self.base_dataset.hf_dataset

    @hf_dataset.setter
    def hf_dataset(self, value) -> None:
        self.base_dataset.hf_dataset = value

    @property
    def fps(self) -> int:
        return self.base_dataset.fps

    @property
    def num_frames(self) -> int:
        return self.base_dataset.num_frames

    @property
    def num_episodes(self) -> int:
        if self.filtered_episode_indices is not None:
            return len(self.filtered_episode_indices)
        return self.base_dataset.num_episodes

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.base_dataset[idx])
        ep_idx = int(item["episode_index"].item() if hasattr(item["episode_index"], "item") else item["episode_index"])
        item[TRAJECTORY_TYPE_FIELD] = self.episode_trajectory_types.get(ep_idx, TRAJECTORY_AUTONOMOUS)
        return item
