#!/usr/bin/env python

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.scripts.lerobot_value_rise_viz import compute_rise_action_advantages_for_dataset
from lerobot.scripts.value_annotate_utils import (
    binarize_advantages,
    compute_task_thresholds,
    write_columns_in_place,
)


def test_rise_advantage_and_indicator_pipeline():
    values = np.array([0.1, 0.3, 0.5, 0.2, 0.4, 0.6], dtype=np.float32)
    episode_indices = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    frame_indices = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    task_indices = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    interventions = np.zeros(6, dtype=np.float32)

    advantages = compute_rise_action_advantages_for_dataset(
        values,
        episode_indices,
        frame_indices,
        chunk_size=50,
        advantage_scaler=1.0,
    )
    assert advantages.shape == values.shape

    thresholds = compute_task_thresholds(task_indices, advantages, positive_ratio=0.5)
    indicators = binarize_advantages(
        task_indices=task_indices,
        advantages=advantages,
        thresholds=thresholds,
        interventions=interventions,
        force_intervention_positive=True,
    )
    assert indicators.dtype == np.int64
    assert set(np.unique(indicators)).issubset({0, 1})


def test_rise_indicator_respects_interventions():
    values = np.linspace(0.0, 1.0, 4, dtype=np.float32)
    episode_indices = np.zeros(4, dtype=np.int64)
    frame_indices = np.arange(4, dtype=np.int64)
    task_indices = np.zeros(4, dtype=np.int64)
    interventions = np.array([0, 1, 0, 0], dtype=np.float32)

    advantages = compute_rise_action_advantages_for_dataset(
        values,
        episode_indices,
        frame_indices,
        chunk_size=50,
    )
    thresholds = compute_task_thresholds(task_indices, advantages, positive_ratio=1.0)
    indicators = binarize_advantages(
        task_indices=task_indices,
        advantages=advantages,
        thresholds=thresholds,
        interventions=interventions,
        force_intervention_positive=True,
    )
    assert indicators[1] == 1


def test_write_columns_in_place_updates_parquet_and_info(tmp_path: Path):
    data_dir = tmp_path / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()

    table = pa.table(
        {
            "index": pa.array([0, 1, 2], type=pa.int64()),
            "episode_index": pa.array([0, 0, 0], type=pa.int64()),
            "frame_index": pa.array([0, 1, 2], type=pa.int64()),
        }
    )
    parquet_path = data_dir / "file-000.parquet"
    pq.write_table(table, parquet_path, compression="snappy")

    info = {
        "features": {
            "index": {"dtype": "int64", "shape": (1,), "names": None},
            "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
            "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
        }
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    value_field = "complementary_info.value"
    advantage_field = "complementary_info.advantage"
    absolute_indices = np.array([0, 1, 2], dtype=np.int64)
    columns = {
        value_field: np.array([0.1, 0.2, 0.3], dtype=np.float32),
        advantage_field: np.array([0.01, 0.02, 0.03], dtype=np.float32),
    }
    feature_infos = {
        value_field: {"dtype": "float32", "shape": (1,), "names": None},
        advantage_field: {"dtype": "float32", "shape": (1,), "names": None},
    }

    write_columns_in_place(
        dataset_root=tmp_path,
        absolute_indices=absolute_indices,
        columns=columns,
        feature_infos=feature_infos,
    )

    updated = pq.read_table(parquet_path)
    assert value_field in updated.schema.names
    assert advantage_field in updated.schema.names
    np.testing.assert_allclose(
        updated[value_field].to_numpy().astype(np.float32),
        columns[value_field],
    )
    np.testing.assert_allclose(
        updated[advantage_field].to_numpy().astype(np.float32),
        columns[advantage_field],
    )

    updated_info = json.loads((meta_dir / "info.json").read_text(encoding="utf-8"))
    assert value_field in updated_info["features"]
    assert advantage_field in updated_info["features"]
