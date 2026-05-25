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

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from analyze_trajectory_types import (  # noqa: E402
    build_trajectory_report,
    format_episode_list_report,
    format_json_report,
    format_text_report,
    sample_episodes_by_type,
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


def _write_episodes_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "episode_index": pa.array([row["episode_index"] for row in rows], type=pa.int64()),
            "length": pa.array([row["length"] for row in rows], type=pa.int64()),
        }
    )
    pq.write_table(table, path)


def _write_minimal_dataset(root: Path) -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    info = {
        "features": {
            "complementary_info.collector_policy_id": {"dtype": "string", "shape": [1]},
            "complementary_info.is_intervention": {"dtype": "float32", "shape": [1]},
        }
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    frame_rows = [
        {"episode_index": 0, "collector_policy_id": "human", "is_intervention": 0.0},
        {"episode_index": 0, "collector_policy_id": "human", "is_intervention": 0.0},
        {"episode_index": 1, "collector_policy_id": "policy", "is_intervention": 0.0},
        {"episode_index": 2, "collector_policy_id": "policy", "is_intervention": 1.0},
        {"episode_index": 2, "collector_policy_id": "human", "is_intervention": 1.0},
    ]
    _write_frame_parquet(root / "data" / "chunk-000" / "file-000.parquet", frame_rows)
    _write_episodes_parquet(
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
        [
            {"episode_index": 0, "length": 2},
            {"episode_index": 1, "length": 1},
            {"episode_index": 2, "length": 2},
        ],
    )


def test_build_trajectory_report_counts(tmp_path: Path):
    dataset_root = tmp_path / "dataset"
    _write_minimal_dataset(dataset_root)

    report = build_trajectory_report(dataset_root)
    summary = report["summary"]

    assert report["totals"]["episodes"] == 3
    assert report["totals"]["frames"] == 5
    assert summary["expert"]["episodes"] == 1
    assert summary["expert"]["frames"] == 2
    assert summary["autonomous"]["episodes"] == 1
    assert summary["autonomous"]["frames"] == 1
    assert summary["intervention"]["episodes"] == 1
    assert summary["intervention"]["frames"] == 2


def test_format_text_and_json_reports(tmp_path: Path):
    dataset_root = tmp_path / "dataset"
    _write_minimal_dataset(dataset_root)
    report = build_trajectory_report(dataset_root)

    text = format_text_report(report)
    assert "trajectory_type" in text
    assert "expert" in text
    assert "intervention" in text
    assert "autonomous" in text

    payload = json.loads(format_json_report(report))
    assert payload["totals"]["episodes"] == 3
    assert payload["episodes_by_type"]["expert"] == [0]


def test_format_episode_list_report(tmp_path: Path):
    dataset_root = tmp_path / "dataset"
    _write_minimal_dataset(dataset_root)
    report = build_trajectory_report(dataset_root)

    listing = format_episode_list_report(report, truncate_threshold=10)
    assert "expert" in listing
    assert "episode_index=[0]" in listing
    assert "episode_index=[2]" in listing or "episode_index preview" in listing


def test_sample_episodes_by_type_with_seed():
    grouped = {
        "expert": list(range(20)),
        "intervention": [100, 101, 102],
        "autonomous": [200],
    }

    sampled_a = sample_episodes_by_type(grouped, sample_num=5, seed=42)
    sampled_b = sample_episodes_by_type(grouped, sample_num=5, seed=42)

    assert sampled_a == sampled_b
    assert len(sampled_a["expert"]) == 5
    assert len(sampled_a["intervention"]) == 3
    assert len(sampled_a["autonomous"]) == 1
    assert sampled_a["expert"] == sorted(sampled_a["expert"])
    assert set(sampled_a["expert"]).issubset(set(grouped["expert"]))


def test_format_episode_list_report_sampled(tmp_path: Path):
    dataset_root = tmp_path / "dataset"
    _write_minimal_dataset(dataset_root)
    report = build_trajectory_report(dataset_root)
    sampled = sample_episodes_by_type(report["episodes_by_type"], sample_num=1, seed=0)

    listing = format_episode_list_report(report, sampled=sampled)
    assert "random sample" in listing
    assert "sampled=1" in listing
    assert "episode_index=" in listing


def test_format_json_report_includes_sampled(tmp_path: Path):
    dataset_root = tmp_path / "dataset"
    _write_minimal_dataset(dataset_root)
    report = build_trajectory_report(dataset_root)
    sampled = sample_episodes_by_type(report["episodes_by_type"], sample_num=1, seed=0)

    payload = json.loads(format_json_report(report, sampled_episodes_by_type=sampled))
    assert "sampled_episodes_by_type" in payload
    assert payload["episodes_by_type"]["expert"] == [0]
    assert set(payload["sampled_episodes_by_type"]["expert"]).issubset({0})
