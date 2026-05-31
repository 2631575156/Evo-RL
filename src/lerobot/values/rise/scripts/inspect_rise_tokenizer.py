#!/usr/bin/env python

"""Inspect RISE Pi0.5 prompt strings and token lengths on a LeRobot dataset.

Example:

```bash
cd /path/to/Evo-RL
PYTHONPATH=src python -m lerobot.values.rise.scripts.inspect_rise_tokenizer \\
  --dataset.repo_id=socks6000 \\
  --dataset.root=/path/to/dataset \\
  --dataset.trajectory_types='[expert,autonomous]' \\
  --value.tokenizer_max_length=200 \\
  --show_examples=5
```
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.trajectory_typed_dataset import TrajectoryTypedDataset
from lerobot.datasets.trajectory_type import dataset_has_trajectory_fields
from lerobot.utils.constants import OBS_STATE
from lerobot.values.rise.configuration_rise import RiseValueConfig
from lerobot.values.rise.processor_rise import (
    inspect_rise_prompt_tokenization,
    normalize_rise_state_np,
    resolve_rise_norm_stats,
    select_state_for_rise_prompt,
)


@dataclass
class _FrameRecord:
    dataset_index: int
    episode_index: int
    frame_index: int
    info: object


def _parse_trajectory_types(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    raw = raw.strip()
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        return [part.strip().strip("'\"") for part in inner.split(",") if part.strip()]
    try:
        parsed = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("--dataset.trajectory_types must be a list, e.g. '[expert,autonomous]'")
    return [str(item) for item in parsed]


def _extract_task(sample: dict) -> str:
    task = sample.get("task")
    if task is None:
        raise KeyError("Dataset sample is missing 'task'.")
    if isinstance(task, (list, tuple)):
        task = task[0]
    return str(task)


def _extract_state(sample: dict, state_feature: str) -> np.ndarray:
    state = sample.get(state_feature)
    if state is None:
        raise KeyError(f"Dataset sample is missing '{state_feature}'.")
    if hasattr(state, "detach"):
        state = state.detach().cpu().numpy()
    return np.asarray(state, dtype=np.float32)


def _extract_index_value(sample: dict, key: str) -> int:
    value = sample.get(key)
    if value is None:
        raise KeyError(f"Dataset sample is missing '{key}'.")
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect RISE tokenizer prompt lengths on a dataset.")
    parser.add_argument("--dataset.repo_id", dest="repo_id", type=str, required=True)
    parser.add_argument("--dataset.root", dest="root", type=str, default=None)
    parser.add_argument(
        "--dataset.trajectory_types",
        dest="trajectory_types",
        type=str,
        default=None,
        help="Optional JSON list filter, e.g. '[expert,autonomous]'",
    )
    parser.add_argument("--value.norm_stats_path", dest="norm_stats_path", type=str, default=None)
    parser.add_argument("--value.action_dim", dest="action_dim", type=int, default=32)
    parser.add_argument("--value.n_future", dest="n_future", type=int, default=1)
    parser.add_argument("--value.tokenizer_max_length", dest="tokenizer_max_length", type=int, default=200)
    parser.add_argument("--value.task_field", dest="task_field", type=str, default="task")
    parser.add_argument("--value.state_feature", dest="state_feature", type=str, default=OBS_STATE)
    parser.add_argument(
        "--value.include_state_in_prompt",
        dest="include_state_in_prompt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include discretized joint state in the language prompt (default: true).",
    )
    parser.add_argument("--max_frames", type=int, default=1000)
    parser.add_argument("--show_examples", type=int, default=3)
    parser.add_argument("--show_truncated_only", action="store_true")
    parser.add_argument("--episode_index", type=int, default=None)
    parser.add_argument("--frame_index", type=int, default=None)
    return parser.parse_args()


def _print_example(record: _FrameRecord) -> None:
    info = record.info
    print(f"\n--- example [dataset_idx={record.dataset_index}, ep={record.episode_index}, frame={record.frame_index}] ---")
    print(
        f"raw_token_len={info.raw_token_len} final_token_len={info.final_token_len} "
        f"truncated={info.was_truncated} padded={info.was_padded}"
    )
    print("prompt:")
    print(info.full_prompt)


def main() -> None:
    args = parse_args()
    trajectory_types = _parse_trajectory_types(args.trajectory_types)

    rise_cfg = RiseValueConfig(
        action_dim=args.action_dim,
        n_future=args.n_future,
        norm_stats_path=args.norm_stats_path,
        tokenizer_max_length=args.tokenizer_max_length,
        task_field=args.task_field,
        state_feature=args.state_feature,
        include_state_in_prompt=args.include_state_in_prompt,
    )

    ds_meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    delta_timestamps = resolve_delta_timestamps(rise_cfg, ds_meta)
    dataset = LeRobotDataset(
        args.repo_id,
        root=args.root,
        delta_timestamps=delta_timestamps,
    )

    if trajectory_types is not None:
        if not dataset_has_trajectory_fields(dataset.meta.features):
            raise ValueError("Dataset has no trajectory fields but --dataset.trajectory_types was provided.")
        dataset = TrajectoryTypedDataset(
            base_dataset=dataset,
            trajectory_types_filter=trajectory_types,
        )

    norm_stats = resolve_rise_norm_stats(rise_cfg, dataset.meta.stats)
    if norm_stats is None:
        raise ValueError(
            "RISE norm stats are required. Provide --value.norm_stats_path or use a dataset with q01/q99 stats."
        )

    raw_lengths: list[int] = []
    truncated_count = 0
    examples: list[_FrameRecord] = []
    truncated_examples: list[_FrameRecord] = []

    total = len(dataset)
    if args.episode_index is not None and args.frame_index is not None:
        indices = range(total)
    else:
        indices = range(min(total, args.max_frames))

    for dataset_index in tqdm(indices, desc="Scanning RISE prompts"):
        sample = dataset[dataset_index]
        episode_index = _extract_index_value(sample, "episode_index")
        frame_index = _extract_index_value(sample, "frame_index")

        if args.episode_index is not None and episode_index != args.episode_index:
            continue
        if args.frame_index is not None and frame_index != args.frame_index:
            continue

        task = _extract_task(sample)
        normalized_state = None
        if args.include_state_in_prompt:
            state = select_state_for_rise_prompt(_extract_state(sample, args.state_feature))
            normalized_state = normalize_rise_state_np(
                state,
                norm_stats,
                max_state_dim=args.action_dim,
            )
        info = inspect_rise_prompt_tokenization(
            task,
            normalized_state,
            max_state_dim=args.action_dim,
            tokenizer_max_length=args.tokenizer_max_length,
            include_state_in_prompt=args.include_state_in_prompt,
        )

        raw_lengths.append(info.raw_token_len)
        if info.was_truncated:
            truncated_count += 1

        record = _FrameRecord(
            dataset_index=dataset_index,
            episode_index=episode_index,
            frame_index=frame_index,
            info=info,
        )
        if info.was_truncated:
            truncated_examples.append(record)
        if len(examples) < args.show_examples and not args.show_truncated_only:
            examples.append(record)

        if args.episode_index is not None and args.frame_index is not None:
            examples = [record]
            break

    if not raw_lengths:
        raise ValueError("No frames matched the requested filters.")

    lengths = np.asarray(raw_lengths, dtype=np.float64)
    print(
        f"\n=== RISE tokenizer scan (tokenizer_max_length={args.tokenizer_max_length}, "
        f"action_dim={args.action_dim}) ==="
    )
    print(f"frames_scanned: {len(raw_lengths)}")
    print(
        f"raw_token_len: mean={lengths.mean():.1f} p99={np.percentile(lengths, 99):.0f} max={lengths.max():.0f}"
    )
    print(f"truncated: {truncated_count} ({100.0 * truncated_count / len(raw_lengths):.1f}%)")

    if args.show_truncated_only:
        examples = truncated_examples[: args.show_examples]

    for record in examples:
        _print_example(record)


if __name__ == "__main__":
    main()
