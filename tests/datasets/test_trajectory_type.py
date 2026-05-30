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

from pathlib import Path
from unittest.mock import MagicMock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.datasets.trajectory_typed_dataset import TrajectoryTypedDataset
from lerobot.datasets.trajectory_type import (
    TRAJECTORY_AUTONOMOUS,
    TRAJECTORY_EXPERT,
    TRAJECTORY_INTERVENTION,
    build_episode_trajectory_types,
    classify_episode,
    filter_episode_indices,
    resolve_episode_indices_to_use,
    summarize_trajectory_types,
    validate_trajectory_types,
)


def _write_frame_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "episode_index": pa.array([row["episode_index"] for row in rows], type=pa.int64()),
            "complementary_info.collector_policy_id": pa.array(
                [row["collector_policy_id"] for row in rows], type=pa.string()
            ),
            "complementary_info.is_intervention": pa.array(
                [row["is_intervention"] for row in rows], type=pa.float32()
            ),
        }
    )
    pq.write_table(table, path)


@pytest.mark.parametrize(
    ("all_collector_human", "has_intervention", "expected"),
    [
        (True, False, TRAJECTORY_EXPERT),
        (True, True, TRAJECTORY_EXPERT),
        (False, True, TRAJECTORY_INTERVENTION),
        (False, False, TRAJECTORY_AUTONOMOUS),
    ],
)
def test_classify_episode(all_collector_human, has_intervention, expected):
    assert (
        classify_episode(
            all_collector_human=all_collector_human,
            has_intervention=has_intervention,
        )
        == expected
    )


def test_validate_trajectory_types_rejects_invalid():
    with pytest.raises(ValueError, match="Invalid trajectory_types"):
        validate_trajectory_types(["expert", "unknown"])


def test_filter_and_resolve_episode_indices():
    episode_types = {0: TRAJECTORY_EXPERT, 1: TRAJECTORY_AUTONOMOUS, 2: TRAJECTORY_INTERVENTION}
    assert filter_episode_indices(episode_types, None) is None
    assert filter_episode_indices(episode_types, ["expert", "intervention"]) == [0, 2]
    assert resolve_episode_indices_to_use(
        episode_trajectory_types=episode_types,
        trajectory_types_filter=["expert"],
        episodes=[0, 1],
    ) == [0]


def test_build_episode_trajectory_types(tmp_path: Path):
    rows = [
        {"episode_index": 0, "collector_policy_id": "human", "is_intervention": 0.0},
        {"episode_index": 0, "collector_policy_id": "human", "is_intervention": 0.0},
        {"episode_index": 1, "collector_policy_id": "policy", "is_intervention": 0.0},
        {"episode_index": 1, "collector_policy_id": "policy", "is_intervention": 0.0},
        {"episode_index": 2, "collector_policy_id": "policy", "is_intervention": 0.0},
        {"episode_index": 2, "collector_policy_id": "human", "is_intervention": 1.0},
    ]
    _write_frame_parquet(tmp_path / "data" / "chunk-000" / "file-000.parquet", rows)

    episode_types = build_episode_trajectory_types(tmp_path)
    assert episode_types == {
        0: TRAJECTORY_EXPERT,
        1: TRAJECTORY_AUTONOMOUS,
        2: TRAJECTORY_INTERVENTION,
    }


def test_summarize_trajectory_types():
    summary = summarize_trajectory_types(
        {0: TRAJECTORY_EXPERT, 1: TRAJECTORY_AUTONOMOUS},
        episode_lengths={0: 10, 1: 20},
    )
    assert summary[TRAJECTORY_EXPERT]["episodes"] == 1
    assert summary[TRAJECTORY_EXPERT]["frames"] == 10
    assert summary[TRAJECTORY_AUTONOMOUS]["frames"] == 20


def test_trajectory_typed_dataset_injects_field_and_filters(tmp_path: Path):
    rows = [
        {"episode_index": 0, "collector_policy_id": "human", "is_intervention": 0.0},
        {"episode_index": 1, "collector_policy_id": "policy", "is_intervention": 0.0},
    ]
    _write_frame_parquet(tmp_path / "data" / "chunk-000" / "file-000.parquet", rows)

    base_dataset = MagicMock()
    base_dataset.root = tmp_path
    base_dataset.episodes = None
    base_dataset.meta = MagicMock()
    base_dataset.repo_id = "local/test"
    base_dataset.image_transforms = None
    base_dataset.delta_timestamps = None
    base_dataset.tolerance_s = 0.0
    base_dataset.revision = None
    base_dataset.video_backend = "pyav"
    base_dataset.features = {}
    base_dataset.__len__.return_value = 2
    base_dataset.__getitem__.side_effect = lambda idx: {
        "episode_index": idx,
        "index": idx,
        "task": "fold socks",
    }

    hf_table = MagicMock()
    hf_table.column_names = ["index"]
    base_dataset.hf_dataset = hf_table

    dataset = TrajectoryTypedDataset(base_dataset, trajectory_types_filter=["expert"])
    assert dataset.filtered_episode_indices == [0]
    item = dataset[0]
    assert item["trajectory_type"] == TRAJECTORY_EXPERT
    assert dataset.hf_dataset is hf_table
    assert dataset.fps == base_dataset.fps

    updated = MagicMock()
    dataset.hf_dataset = updated
    assert base_dataset.hf_dataset is updated


def test_episode_aware_sampler_accepts_frame_indices():
    sampler = EpisodeAwareSampler(
        dataset_from_indices=[0, 2, 4],
        dataset_to_indices=[2, 4, 6],
        frame_indices=[1, 3, 5],
        shuffle=False,
    )
    assert sampler.indices == [1, 3, 5]
