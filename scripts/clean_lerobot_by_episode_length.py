#!/usr/bin/env python3
"""Create a cleaned LeRobot dataset by keeping episodes within a length range.

This script is intentionally metadata-driven and streams one episode parquet at a
time. It avoids constructing ``LeRobotDataset`` for the source dataset, because
that would try to load the full image dataset before we have removed bad shards.
"""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.utils import write_stats


STATS_PREFIX = "stats/"
REQUIRED_INFO_TOTALS = ("total_episodes", "total_frames", "splits")


@dataclass(frozen=True)
class RewriteTask:
    src_path: Path
    dst_path: Path
    new_episode_index: int
    new_global_start: int
    expected_length: int
    task_mapping: dict[int, int]
    temp_root: Path | None


def _load_info(root: Path) -> dict:
    with (root / "meta" / "info.json").open() as f:
        return json.load(f)


def _write_info(root: Path, info: dict) -> None:
    path = root / "meta" / "info.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(info, f, indent=4)


def _read_all_episode_rows(root: Path) -> pd.DataFrame:
    paths = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode metadata parquet files under {root / 'meta' / 'episodes'}")
    return pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)


def _normalize_image_stat(value: object) -> object:
    """Convert pandas object arrays for image stats back to numeric arrays."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        flat_values = []
        for item in value:
            while isinstance(item, np.ndarray):
                item = item.flatten()[0]
            flat_values.append(item)
        if len(flat_values) == 3:
            return np.array(flat_values, dtype=np.float64).reshape(3, 1, 1)
    elif isinstance(value, np.ndarray) and value.shape == (3,):
        return value.reshape(3, 1, 1)
    return value


def _stats_from_row(row: pd.Series, features: dict) -> dict[str, dict[str, np.ndarray]]:
    episode_stats: dict[str, dict[str, np.ndarray]] = {}
    for key, value in row.items():
        if not key.startswith(STATS_PREFIX):
            continue
        feature_name, stat_name = key.removeprefix(STATS_PREFIX).rsplit("/", 1)
        if feature_name not in episode_stats:
            episode_stats[feature_name] = {}
        if features.get(feature_name, {}).get("dtype") in {"image", "video"} and stat_name != "count":
            value = _normalize_image_stat(value)
        episode_stats[feature_name][stat_name] = np.asarray(value)
    return episode_stats


def _constant_scalar_stats(value: int, count: int) -> dict[str, np.ndarray]:
    scalar = float(value)
    return {
        "min": np.array([value], dtype=np.int64),
        "max": np.array([value], dtype=np.int64),
        "mean": np.array([scalar], dtype=np.float64),
        "std": np.array([0.0], dtype=np.float64),
        "count": np.array([count], dtype=np.int64),
        "q01": np.array([scalar], dtype=np.float64),
        "q10": np.array([scalar], dtype=np.float64),
        "q50": np.array([scalar], dtype=np.float64),
        "q90": np.array([scalar], dtype=np.float64),
        "q99": np.array([scalar], dtype=np.float64),
    }


def _range_index_stats(start: int, length: int) -> dict[str, np.ndarray]:
    values = np.arange(start, start + length, dtype=np.float64)
    return {
        "min": np.array([start], dtype=np.int64),
        "max": np.array([start + length - 1], dtype=np.int64),
        "mean": np.array([values.mean()], dtype=np.float64),
        "std": np.array([values.std()], dtype=np.float64),
        "count": np.array([length], dtype=np.int64),
        "q01": np.array([np.quantile(values, 0.01)], dtype=np.float64),
        "q10": np.array([np.quantile(values, 0.10)], dtype=np.float64),
        "q50": np.array([np.quantile(values, 0.50)], dtype=np.float64),
        "q90": np.array([np.quantile(values, 0.90)], dtype=np.float64),
        "q99": np.array([np.quantile(values, 0.99)], dtype=np.float64),
    }


def _update_flat_stats_columns(row: pd.Series, episode_stats: dict[str, dict[str, np.ndarray]]) -> None:
    for feature_name, stats in episode_stats.items():
        for stat_name, value in stats.items():
            row[f"{STATS_PREFIX}{feature_name}/{stat_name}"] = value


def _cell_for_parquet(column: str, value: object) -> object:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            item = value.item()
            return [item] if column.startswith(STATS_PREFIX) else item
        return [_cell_for_parquet(column, item) for item in value.tolist()]
    if isinstance(value, list):
        return [_cell_for_parquet(column, item) for item in value]
    return value


def _metadata_for_parquet(episodes: pd.DataFrame) -> pd.DataFrame:
    serializable = episodes.copy()
    for column in serializable.columns:
        if column == "tasks" or column.startswith(STATS_PREFIX):
            serializable[column] = serializable[column].map(lambda value: _cell_for_parquet(column, value))
    return serializable


def _replace_column(table: pa.Table, name: str, array: pa.Array) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index == -1:
        raise KeyError(f"Column not found: {name}")
    return table.set_column(index, table.schema.field(index), array)


def _rewrite_episode_parquet(
    src_path: Path,
    dst_path: Path,
    new_episode_index: int,
    new_global_start: int,
    task_mapping: dict[int, int],
    temp_root: Path | None = None,
) -> int:
    table = pq.read_table(src_path)
    length = table.num_rows
    table = _replace_column(table, "episode_index", pa.array([new_episode_index] * length, type=pa.int64()))
    table = _replace_column(
        table,
        "index",
        pa.array(range(new_global_start, new_global_start + length), type=pa.int64()),
    )

    if task_mapping:
        old_task_values = table.column("task_index").to_pylist()
        table = _replace_column(
            table,
            "task_index",
            pa.array([task_mapping[int(value)] for value in old_task_values], type=pa.int64()),
        )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    write_path = dst_path
    local_tmp_path: Path | None = None
    efs_tmp_path = dst_path.with_name(dst_path.name + ".tmp")

    if temp_root is not None:
        local_tmp_path = temp_root / f"episode-{new_episode_index:06d}.parquet"
        local_tmp_path.parent.mkdir(parents=True, exist_ok=True)
        write_path = local_tmp_path

    # Image bytes are already PNG-compressed, so extra parquet compression mostly burns CPU
    # without shrinking files. Keep writes lightweight for large EFS-hosted datasets.
    pq.write_table(table, write_path, compression=None, use_dictionary=False, write_statistics=False)

    if local_tmp_path is not None:
        efs_tmp_path.unlink(missing_ok=True)
        shutil.copyfile(local_tmp_path, efs_tmp_path)
        local_tmp_path.unlink(missing_ok=True)
        efs_tmp_path.replace(dst_path)

    return length


def _run_rewrite_task(task: RewriteTask) -> tuple[int, int]:
    if task.dst_path.exists():
        try:
            metadata = pq.ParquetFile(task.dst_path).metadata
            if metadata.num_rows == task.expected_length:
                return task.new_episode_index, task.expected_length
        except Exception:  # noqa: BLE001
            pass
        task.dst_path.unlink(missing_ok=True)
    task.dst_path.with_name(task.dst_path.name + ".tmp").unlink(missing_ok=True)

    written = _rewrite_episode_parquet(
        task.src_path,
        task.dst_path,
        task.new_episode_index,
        task.new_global_start,
        task.task_mapping,
        task.temp_root,
    )
    if written != task.expected_length:
        raise RuntimeError(
            f"Length changed while writing episode {task.new_episode_index}: "
            f"{task.expected_length} -> {written}"
        )
    return task.new_episode_index, written


def _validate_source_metadata(root: Path, episodes: pd.DataFrame, data_path_pattern: str) -> None:
    problems: list[str] = []
    for _, row in tqdm(
        episodes.iterrows(), total=len(episodes), desc="Validating source parquet metadata"
    ):
        rel = data_path_pattern.format(
            chunk_index=int(row["data/chunk_index"]),
            file_index=int(row["data/file_index"]),
        )
        parquet_path = root / rel
        if not parquet_path.exists():
            problems.append(f"missing file for episode {row['episode_index']}: {parquet_path}")
            continue
        try:
            metadata = pq.ParquetFile(parquet_path).metadata
        except Exception as exc:  # noqa: BLE001
            problems.append(f"unreadable metadata for episode {row['episode_index']}: {exc}")
            continue
        if metadata.num_rows != int(row["length"]):
            problems.append(
                f"row mismatch for episode {row['episode_index']}: "
                f"meta length={row['length']} parquet rows={metadata.num_rows}"
            )
    if problems:
        preview = "\n".join(problems[:20])
        raise RuntimeError(f"Source dataset metadata validation failed ({len(problems)} issues):\n{preview}")


def clean_dataset(
    src_root: Path,
    dst_root: Path,
    min_length: int,
    max_length: int,
    repo_id: str,
    workers: int,
    resume: bool,
    temp_root: Path | None,
) -> None:
    if dst_root.exists() and not resume:
        raise FileExistsError(f"Output directory already exists: {dst_root}")

    info = _load_info(src_root)
    episodes = _read_all_episode_rows(src_root)
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)

    keep_mask = (episodes["length"] >= min_length) & (episodes["length"] <= max_length)
    kept = episodes[keep_mask].copy().reset_index(drop=True)
    removed = episodes[~keep_mask].copy().reset_index(drop=True)
    if kept.empty:
        raise ValueError("No episodes remain after applying the length filter")

    expected_total_frames = int(kept["length"].sum())
    print(f"[INFO] source episodes:  {len(episodes)}")
    print(f"[INFO] removed episodes: {len(removed)}")
    print(f"[INFO] kept episodes:    {len(kept)}")
    print(f"[INFO] kept frames:      {expected_total_frames}")
    print("[INFO] first removed episodes:")
    for row in removed.head(20).itertuples(index=False):
        print(f"       episode={row.episode_index} length={row.length}")

    _validate_source_metadata(src_root, episodes, info["data_path"])

    dst_root.mkdir(parents=True, exist_ok=resume)
    (dst_root / "meta").mkdir(parents=True, exist_ok=True)
    tasks_dst = dst_root / "meta" / "tasks.parquet"
    if not tasks_dst.exists():
        shutil.copy2(src_root / "meta" / "tasks.parquet", tasks_dst)

    src_tasks = pd.read_parquet(src_root / "meta" / "tasks.parquet")
    dst_tasks = pd.read_parquet(dst_root / "meta" / "tasks.parquet")
    task_mapping = {old_idx: old_idx for old_idx in range(len(src_tasks))}
    if len(src_tasks) != len(dst_tasks):
        raise RuntimeError("Unexpected task table mismatch after copy")

    chunks_size = int(info.get("chunks_size", 1000))
    all_episode_stats: list[dict[str, dict[str, np.ndarray]]] = []
    output_rows: list[pd.Series] = []
    rewrite_tasks: list[RewriteTask] = []
    global_index = 0

    for new_ep_idx, (_, row) in enumerate(tqdm(kept.iterrows(), total=len(kept), desc="Preparing rewrite")):
        old_ep_idx = int(row["episode_index"])
        length = int(row["length"])
        new_chunk_idx = new_ep_idx // chunks_size
        new_file_idx = new_ep_idx % chunks_size

        src_rel = info["data_path"].format(
            chunk_index=int(row["data/chunk_index"]),
            file_index=int(row["data/file_index"]),
        )
        dst_rel = info["data_path"].format(chunk_index=new_chunk_idx, file_index=new_file_idx)
        rewrite_tasks.append(
            RewriteTask(
                src_path=src_root / src_rel,
                dst_path=dst_root / dst_rel,
                new_episode_index=new_ep_idx,
                new_global_start=global_index,
                expected_length=length,
                task_mapping=task_mapping,
                temp_root=temp_root,
            )
        )

        episode_stats = _stats_from_row(row, info["features"])
        episode_stats["episode_index"] = _constant_scalar_stats(new_ep_idx, length)
        episode_stats["index"] = _range_index_stats(global_index, length)
        all_episode_stats.append(episode_stats)

        out_row = row.copy()
        out_row["episode_index"] = new_ep_idx
        out_row["data/chunk_index"] = new_chunk_idx
        out_row["data/file_index"] = new_file_idx
        out_row["dataset_from_index"] = global_index
        out_row["dataset_to_index"] = global_index + length
        out_row["meta/episodes/chunk_index"] = 0
        out_row["meta/episodes/file_index"] = 0
        _update_flat_stats_columns(out_row, episode_stats)
        output_rows.append(out_row)

        global_index += length

    if global_index != expected_total_frames:
        raise RuntimeError(f"Frame count mismatch: expected {expected_total_frames}, wrote {global_index}")

    print(f"[INFO] rewriting data with {workers} workers...")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_rewrite_task, task) for task in rewrite_tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Rewriting data"):
            future.result()

    out_episodes = pd.DataFrame(output_rows, columns=episodes.columns)
    meta_path = dst_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    _metadata_for_parquet(out_episodes).to_parquet(meta_path, index=False)

    new_info = dict(info)
    new_info["total_episodes"] = int(len(out_episodes))
    new_info["total_frames"] = int(global_index)
    new_info["total_tasks"] = int(len(dst_tasks))
    new_info["splits"] = {"train": f"0:{len(out_episodes)}"}
    _write_info(dst_root, new_info)

    print("[INFO] aggregating stats...")
    write_stats(aggregate_stats(all_episode_stats), dst_root)

    for key in REQUIRED_INFO_TOTALS:
        if key not in new_info:
            raise RuntimeError(f"Missing required info key after rewrite: {key}")

    print(f"[OK] cleaned dataset written to: {dst_root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", type=Path, required=True)
    parser.add_argument("--dst-root", type=Path, required=True)
    parser.add_argument("--min-length", type=int, default=300)
    parser.add_argument("--max-length", type=int, default=750)
    parser.add_argument("--repo-id", type=str, default="lerobot_socks3000_clean_len300_750")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--temp-root", type=Path, default=None)
    args = parser.parse_args()

    clean_dataset(
        src_root=args.src_root,
        dst_root=args.dst_root,
        min_length=args.min_length,
        max_length=args.max_length,
        repo_id=args.repo_id,
        workers=args.workers,
        resume=args.resume,
        temp_root=args.temp_root,
    )


if __name__ == "__main__":
    main()
