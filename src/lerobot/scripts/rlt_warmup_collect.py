#!/usr/bin/env python3

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from lerobot.policies.rlt.configuration_rlt import RLTActorCriticConfig
from lerobot.policies.rlt.replay_buffer import RLTReplayBuffer, default_replay_meta

logger = logging.getLogger(__name__)


def _append_synthetic_warmup(
    replay: RLTReplayBuffer,
    *,
    steps: int,
    chunk_length: int,
    action_dim: int,
    proprio_dim: int,
    rl_token_dim: int,
) -> None:
    rng = np.random.default_rng(0)
    x_dim = rl_token_dim + proprio_dim
    for start in range(0, max(steps - chunk_length + 1, 1), chunk_length):
        done = start + chunk_length >= steps
        ref = rng.uniform(-0.2, 0.2, size=(chunk_length * action_dim,)).astype(np.float32)
        replay.append(
            {
                "x": rng.normal(0.0, 0.05, size=(x_dim,)).astype(np.float32),
                "action_chunk": ref.copy(),
                "reference_chunk": ref.copy(),
                "reward_chunk": np.float32(1.0 if done else 0.0),
                "done": np.bool_(done),
                "next_x": np.zeros((x_dim,), dtype=np.float32)
                if done
                else rng.normal(0.0, 0.05, size=(x_dim,)).astype(np.float32),
                "next_reference_chunk": np.zeros((chunk_length * action_dim,), dtype=np.float32)
                if done
                else rng.uniform(-0.2, 0.2, size=(chunk_length * action_dim,)).astype(np.float32),
                "is_intervention": np.bool_(False),
                "episode_index": np.int64(0),
                "start_step": np.int64(start),
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="RLT warmup collect：safe/dry-run 下生成可训练 replay。")
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--policy-path", type=str, default=None)
    parser.add_argument("--token-path", type=Path, default=None)
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--control-hz", type=int, default=50)
    parser.add_argument("--vla-horizon", type=int, default=50)
    parser.add_argument("--chunk-length", type=int, default=10)
    parser.add_argument("--action-dim", type=int, default=14)
    parser.add_argument("--proprio-dim", type=int, default=14)
    parser.add_argument("--rl-token-dim", type=int, default=2048)
    parser.add_argument("--replay-capacity", type=int, default=200000)
    parser.add_argument("--left-can-port", type=str, default=None)
    parser.add_argument("--right-can-port", type=str, default=None)
    parser.add_argument("--cameras", nargs="*", default=[])
    parser.add_argument("--safe-mode", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    if not args.safe_mode and not args.dry_run:
        # 真实 warmup 需要接入 ARX5 推理循环、VLA chunk 执行和 raw recorder 热键。
        # TODO: Need checking!
        raise NotImplementedError("Real robot warmup collection is not wired yet; pass --safe-mode or --dry-run.")

    rl_cfg = RLTActorCriticConfig(
        chunk_length=args.chunk_length,
        action_dim=args.action_dim,
        proprio_dim=args.proprio_dim,
        rl_token_dim=args.rl_token_dim,
        replay_capacity=args.replay_capacity,
    )
    replay = RLTReplayBuffer(capacity=args.replay_capacity)
    _append_synthetic_warmup(
        replay,
        steps=args.warmup_steps,
        chunk_length=args.chunk_length,
        action_dim=args.action_dim,
        proprio_dim=args.proprio_dim,
        rl_token_dim=args.rl_token_dim,
    )
    replay.save(args.replay_root, meta=default_replay_meta(rl_cfg, stride=args.stride))
    logger.info("Wrote %d warmup transitions to %s", len(replay), args.replay_root)


if __name__ == "__main__":
    main()
