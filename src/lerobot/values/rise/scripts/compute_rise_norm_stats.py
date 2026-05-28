#!/usr/bin/env python

"""Compute RISE quantile normalization statistics from an Evo-RL LeRobotDataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.values.rise.configuration_rise import RiseValueConfig
from lerobot.values.rise.vendor_setup import ensure_openpi_value_path


def _pad_last_dim(array: np.ndarray, dim: int) -> np.ndarray:
    if array.shape[-1] >= dim:
        return array[..., :dim]
    pad_width = [(0, 0)] * (array.ndim - 1) + [(0, dim - array.shape[-1])]
    return np.pad(array, pad_width, mode="constant")


def _clip_joint_values(array: np.ndarray) -> np.ndarray:
    return np.where(array > np.pi, 0.0, np.where(array < -np.pi, 0.0, array))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute RISE q01/q99 norm stats for a LeRobot dataset.")
    parser.add_argument("--dataset.repo_id", dest="repo_id", type=str, required=True)
    parser.add_argument("--dataset.root", dest="root", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to write norm_stats.json.")
    parser.add_argument("--action_dim", type=int, default=32)
    parser.add_argument("--action_horizon", type=int, default=50)
    parser.add_argument("--n_future", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_frames", type=int, default=None, help="Optional cap for faster dry runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_openpi_value_path()
    from openpi_value.shared import normalize as rise_normalize

    rise_cfg = RiseValueConfig(
        action_dim=args.action_dim,
        action_horizon=args.action_horizon,
        n_future=args.n_future,
    )

    ds_meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    delta_timestamps = resolve_delta_timestamps(rise_cfg, ds_meta)
    dataset = LeRobotDataset(
        args.repo_id,
        root=args.root,
        delta_timestamps=delta_timestamps,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    stats = {key: rise_normalize.RunningStats() for key in ("state", "actions")}
    max_batches = None
    if args.max_frames is not None:
        max_batches = max(1, args.max_frames // args.batch_size)

    progress = tqdm(loader, desc="Computing RISE norm stats", total=max_batches)
    for batch_idx, batch in enumerate(progress):
        if max_batches is not None and batch_idx >= max_batches:
            break

        state = batch[OBS_STATE]
        if isinstance(state, torch.Tensor):
            state_np = state.detach().cpu().numpy()
        else:
            state_np = np.asarray(state)
        state_np = _clip_joint_values(_pad_last_dim(state_np, args.action_dim))
        stats["state"].update(state_np)

        actions = batch[ACTION]
        if isinstance(actions, torch.Tensor):
            actions_np = actions.detach().cpu().numpy()
        else:
            actions_np = np.asarray(actions)
        actions_np = _clip_joint_values(_pad_last_dim(actions_np, args.action_dim))
        stats["actions"].update(actions_np)

    norm_stats = {key: stat.get_statistics() for key, stat in stats.items()}
    output_dir = Path(args.output_dir).expanduser()
    rise_normalize.save(output_dir, norm_stats)
    print(f"Wrote RISE norm stats to {output_dir / 'norm_stats.json'}")


if __name__ == "__main__":
    main()
