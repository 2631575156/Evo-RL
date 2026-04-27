#!/usr/bin/env python3

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

import torch

from lerobot.policies.rlt.configuration_rlt import RLTActorCriticConfig, RLTConfig, RLTDataConfig, save_rlt_config
from lerobot.policies.rlt.replay_buffer import RLTReplayBuffer
from lerobot.policies.rlt.td3_trainer import RLTTD3Trainer
from lerobot.policies.rlt.utils import copy_last_checkpoint, make_actor_critic, save_checkpoint, save_json

logger = logging.getLogger(__name__)


def _save_online_checkpoint(output_dir: Path, trainer: RLTTD3Trainer, cfg: RLTConfig, step: int) -> None:
    step_dir = output_dir / "checkpoints" / f"step_{step:08d}"
    save_checkpoint(step_dir / "actor.pt", {"model": trainer.actor.state_dict(), "state": asdict(trainer.state)})
    save_checkpoint(step_dir / "critic.pt", {"model": trainer.critic.state_dict(), "state": asdict(trainer.state)})
    save_checkpoint(step_dir / "actor_target.pt", {"model": trainer.actor_tgt.state_dict()})
    save_checkpoint(step_dir / "critic_target.pt", {"model": trainer.critic_tgt.state_dict()})
    save_checkpoint(step_dir / "optim_actor.pt", {"optim": trainer.actor_optim.state_dict()})
    save_checkpoint(step_dir / "optim_critic.pt", {"optim": trainer.critic_optim.state_dict()})
    save_json(step_dir / "replay_state.json", asdict(trainer.state))
    # 离线 replay learner 未必拿得到 LeRobot stats，这里写 identity stats 仅保证导出文件完整。
    # TODO: Need checking!
    save_json(step_dir / "stats.json", {"action": {"q01": [-1.0] * cfg.rl.action_dim, "q99": [1.0] * cfg.rl.action_dim}})
    save_rlt_config(cfg, step_dir / "rlt_config.json")
    copy_last_checkpoint(step_dir, output_dir / "checkpoints" / "last")


def main() -> None:
    parser = argparse.ArgumentParser(description="RLT online TD3 learner. 真机采集部分保持独立，当前入口可直接训练 replay。")
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--policy-path", type=str, default=None)
    parser.add_argument("--token-path", type=Path, default=None)
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--control-hz", type=int, default=50)
    parser.add_argument("--vla-horizon", type=int, default=50)
    parser.add_argument("--chunk-length", type=int, default=10)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--max-episodes", type=int, default=1000)
    parser.add_argument("--replay-capacity", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--min-replay-size", type=int, default=256)
    parser.add_argument("--update-to-data-ratio", type=int, default=5)
    parser.add_argument("--critic-updates-per-actor-update", type=int, default=2)
    parser.add_argument("--actor-hidden-dims", type=int, nargs="+", default=[1024, 1024, 1024])
    parser.add_argument("--critic-hidden-dims", type=int, nargs="+", default=[1024, 1024, 1024])
    parser.add_argument("--actor-std", type=float, default=0.05)
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--target-tau", type=float, default=0.005)
    parser.add_argument("--target-noise-std", type=float, default=0.02)
    parser.add_argument("--target-noise-clip", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--reference-dropout-min", type=float, default=0.05)
    parser.add_argument("--reference-dropout-max", type=float, default=0.50)
    parser.add_argument("--reference-dropout-schedule-steps", type=int, default=20000)
    parser.add_argument("--save-freq", type=int, default=1000)
    parser.add_argument("--action-dim", type=int, default=14)
    parser.add_argument("--proprio-dim", type=int, default=14)
    parser.add_argument("--rl-token-dim", type=int, default=2048)
    parser.add_argument("--num-update-groups", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--safe-mode", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="只训练已有 replay，不连接机器人。")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    device = torch.device(args.device)

    rl_cfg = RLTActorCriticConfig(
        chunk_length=args.chunk_length,
        action_dim=args.action_dim,
        proprio_dim=args.proprio_dim,
        rl_token_dim=args.rl_token_dim,
        actor_hidden_dims=tuple(args.actor_hidden_dims),
        critic_hidden_dims=tuple(args.critic_hidden_dims),
        actor_std=args.actor_std,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        gamma=args.gamma,
        tau=args.target_tau,
        target_noise_std=args.target_noise_std,
        target_noise_clip=args.target_noise_clip,
        beta=args.beta,
        reference_dropout_min=args.reference_dropout_min,
        reference_dropout_max=args.reference_dropout_max,
        reference_dropout_schedule_steps=args.reference_dropout_schedule_steps,
        update_to_data_ratio=args.update_to_data_ratio,
        critic_updates_per_actor_update=args.critic_updates_per_actor_update,
        batch_size=args.batch_size,
        replay_capacity=args.replay_capacity,
    )
    cfg = RLTConfig(
        rl=rl_cfg,
        data=RLTDataConfig(
            control_hz=args.control_hz,
            vla_horizon=args.vla_horizon,
            chunk_length=args.chunk_length,
            stride=args.stride,
            warmup_steps=args.warmup_steps,
            action_dim=args.action_dim,
            proprio_dim=args.proprio_dim,
        ),
    )

    if not args.safe_mode and not args.dry_run:
        # 真机边采集边训练需要接 ARX5 runtime 与人工介入键盘事件；当前入口先保证 learner/replay 闭环。
        # TODO: Need checking!
        raise NotImplementedError("Real robot online collection is not wired in this entry yet; use --dry-run or --safe-mode.")

    replay = RLTReplayBuffer.load(args.replay_root, capacity=args.replay_capacity)
    if len(replay) < args.min_replay_size:
        raise RuntimeError(f"Replay size {len(replay)} < min_replay_size {args.min_replay_size}")

    actor, critic = make_actor_critic(rl_cfg)
    trainer = RLTTD3Trainer(actor, critic, rl_cfg, device=device)
    total_groups = args.num_update_groups
    if total_groups is None:
        total_groups = max(1, args.update_to_data_ratio * len(replay))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_rlt_config(cfg, args.output_dir / "rlt_config.json")
    for group_idx in range(1, total_groups + 1):
        metrics = trainer.update_group(lambda: replay.sample(args.batch_size, device=device))
        if group_idx == 1 or group_idx % 20 == 0:
            logger.info("update_group=%d metrics=%s", group_idx, metrics)
        if trainer.state.num_actor_updates % args.save_freq == 0 or group_idx == total_groups:
            _save_online_checkpoint(args.output_dir, trainer, cfg, trainer.state.num_actor_updates)

    logger.info("RLT online learner finished: %s", args.output_dir)


if __name__ == "__main__":
    main()
