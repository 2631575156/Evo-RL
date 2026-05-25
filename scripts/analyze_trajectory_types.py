#!/usr/bin/env python3

"""Summarize expert / intervention / autonomous trajectory counts for a LeRobot dataset.

Run from the Evo-RL repo root with ``PYTHONPATH=src`` or after installing the package:

```bash
python scripts/analyze_trajectory_types.py \\
  --dataset-root /path/to/lerobot_dataset

python scripts/analyze_trajectory_types.py \\
  --dataset-root /path/to/lerobot_dataset \\
  --list-episodes-num 10 \\
  --seed 42
```
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

from lerobot.datasets.trajectory_type import (
    TRAJECTORY_AUTONOMOUS,
    TRAJECTORY_EXPERT,
    TRAJECTORY_INTERVENTION,
    VALID_TRAJECTORY_TYPES,
    build_episode_trajectory_types,
    dataset_has_trajectory_fields,
    summarize_trajectory_types,
)
from lerobot.datasets.utils import load_episodes, load_info

logger = logging.getLogger(__name__)

LIST_EPISODES_PREVIEW_LIMIT = 20
LIST_EPISODES_TRUNCATE_THRESHOLD = 500


def resolve_dataset_root(dataset_root: Path) -> Path:
    root = dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")
    if not (root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"LeRobot layout requires meta/info.json under {root}")
    if not (root / "data").is_dir():
        raise FileNotFoundError(f"LeRobot layout requires data/ under {root}")
    return root


def _load_episode_lengths(dataset_root: Path) -> dict[int, int]:
    episodes = load_episodes(dataset_root)
    names = episodes.column_names
    if "length" not in names:
        logger.warning("Episodes table has no 'length' column; frame counts will be zero.")
        return {}
    if "episode_index" in names:
        episode_indices = episodes["episode_index"]
    else:
        logger.warning("Episodes table has no 'episode_index'; using row indices as ids.")
        episode_indices = list(range(len(episodes)))

    return {
        int(episode_indices[i]): int(episodes["length"][i])
        for i in range(len(episodes))
    }


def _group_episodes_by_type(episode_types: dict[int, str]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {traj_type: [] for traj_type in VALID_TRAJECTORY_TYPES}
    for ep_idx, traj_type in sorted(episode_types.items()):
        grouped[traj_type].append(ep_idx)
    return grouped


def sample_episodes_by_type(
    grouped: dict[str, list[int]],
    *,
    sample_num: int,
    seed: int | None = None,
) -> dict[str, list[int]]:
    rng = random.Random(seed)
    return {
        traj_type: sorted(rng.sample(episode_ids, min(sample_num, len(episode_ids))))
        for traj_type, episode_ids in grouped.items()
    }


def build_trajectory_report(dataset_root: Path) -> dict[str, Any]:
    root = resolve_dataset_root(dataset_root)
    info = load_info(root)
    has_trajectory_fields = dataset_has_trajectory_fields(info["features"])
    if not has_trajectory_fields:
        logger.warning(
            "Dataset schema lacks trajectory classification fields "
            "('complementary_info.collector_policy_id' / 'complementary_info.is_intervention'). "
            "Episodes may all be labeled as autonomous."
        )

    episode_types = build_episode_trajectory_types(root)
    episode_lengths = _load_episode_lengths(root)
    summary = summarize_trajectory_types(episode_types, episode_lengths=episode_lengths)
    grouped_episodes = _group_episodes_by_type(episode_types)

    total_episodes = len(episode_types)
    total_frames = sum(int(episode_lengths.get(ep_idx, 0)) for ep_idx in episode_types)

    return {
        "dataset_root": str(root),
        "has_trajectory_fields": has_trajectory_fields,
        "episode_trajectory_types": episode_types,
        "episodes_by_type": grouped_episodes,
        "summary": summary,
        "totals": {
            "episodes": total_episodes,
            "frames": total_frames,
        },
    }


def format_text_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"dataset_root: {report['dataset_root']}")
    lines.append(f"total_episodes: {report['totals']['episodes']}")
    lines.append(f"total_frames:   {report['totals']['frames']}")
    lines.append("")
    lines.append(
        f"{'trajectory_type':<16} {'episodes':>10} {'ep_ratio':>10} {'frames':>12} {'frame_ratio':>12}"
    )

    for traj_type in (TRAJECTORY_EXPERT, TRAJECTORY_INTERVENTION, TRAJECTORY_AUTONOMOUS):
        stats = report["summary"][traj_type]
        lines.append(
            f"{traj_type:<16} "
            f"{int(stats['episodes']):>10} "
            f"{float(stats['episode_ratio']):>10.4f} "
            f"{int(stats['frames']):>12} "
            f"{float(stats['frame_ratio']):>12.4f}"
        )
    return "\n".join(lines)


def format_episode_list_report(
    report: dict[str, Any],
    *,
    preview_limit: int = LIST_EPISODES_PREVIEW_LIMIT,
    truncate_threshold: int = LIST_EPISODES_TRUNCATE_THRESHOLD,
    sampled: dict[str, list[int]] | None = None,
) -> str:
    grouped: dict[str, list[int]] = report["episodes_by_type"]
    if sampled is not None:
        lines: list[str] = ["", "Episodes by trajectory type (random sample):"]
        for traj_type in (TRAJECTORY_EXPERT, TRAJECTORY_INTERVENTION, TRAJECTORY_AUTONOMOUS):
            episode_ids = grouped[traj_type]
            sampled_ids = sampled[traj_type]
            lines.append(f"- {traj_type}: count={len(episode_ids)}, sampled={len(sampled_ids)}")
            lines.append(f"  episode_index={sampled_ids}")
        return "\n".join(lines)

    lines = ["", "Episodes by trajectory type:"]
    for traj_type in (TRAJECTORY_EXPERT, TRAJECTORY_INTERVENTION, TRAJECTORY_AUTONOMOUS):
        episode_ids = grouped[traj_type]
        lines.append(f"- {traj_type}: count={len(episode_ids)}")
        if len(episode_ids) <= truncate_threshold:
            lines.append(f"  episode_index={episode_ids}")
        else:
            preview = episode_ids[:preview_limit]
            lines.append(
                f"  episode_index preview (first {preview_limit} of {len(episode_ids)}): {preview}"
            )
    return "\n".join(lines)


def format_json_report(
    report: dict[str, Any],
    *,
    include_episode_map: bool = True,
    sampled_episodes_by_type: dict[str, list[int]] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "dataset_root": report["dataset_root"],
        "has_trajectory_fields": report["has_trajectory_fields"],
        "totals": report["totals"],
        "summary": report["summary"],
        "episodes_by_type": report["episodes_by_type"],
    }
    if sampled_episodes_by_type is not None:
        payload["sampled_episodes_by_type"] = sampled_episodes_by_type
    if include_episode_map:
        payload["episode_trajectory_types"] = {
            str(ep_idx): traj_type for ep_idx, traj_type in report["episode_trajectory_types"].items()
        }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="LeRobot dataset root (must contain meta/info.json and data/).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output JSON instead of human-readable text.",
    )
    parser.add_argument(
        "--list-episodes",
        action="store_true",
        help="Print episode_index lists grouped by trajectory type.",
    )
    parser.add_argument(
        "--list-episodes-num",
        type=int,
        default=None,
        metavar="N",
        help="Randomly sample N episode_index values per trajectory type.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for --list-episodes-num (optional, for reproducibility).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce logging verbosity.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(levelname)s: %(message)s")

    report = build_trajectory_report(args.dataset_root)

    sampled = None
    if args.list_episodes_num is not None:
        if args.list_episodes_num <= 0:
            parser.error("--list-episodes-num must be a positive integer")
        sampled = sample_episodes_by_type(
            report["episodes_by_type"],
            sample_num=args.list_episodes_num,
            seed=args.seed,
        )

    if args.json:
        print(format_json_report(report, sampled_episodes_by_type=sampled))
    else:
        print(format_text_report(report))
        if sampled is not None:
            print(format_episode_list_report(report, sampled=sampled))
        elif args.list_episodes:
            print(format_episode_list_report(report))


if __name__ == "__main__":
    main()
