#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lerobot.rlt.configuration_rlt import RLTPathsConfig, RLTPolicyConfig, RLTTokenConfig, RLTTrainingConfig
from lerobot.rlt.train_policy import train_rlt_policy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RLT TD3-style actor-critic.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset.root", dest="dataset_root", type=Path, required=True)
    parser.add_argument("--dataset.repo_id", dest="dataset_repo_id", type=str, required=True)
    parser.add_argument("--base-policy-path", type=str, required=True)
    parser.add_argument("--token-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rlt/policy"))
    parser.add_argument("--stats-path", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--task-filter", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every-steps", type=int, default=50)
    parser.add_argument("--replay-materialize-batch-size", type=int, default=4)
    parser.add_argument("--chunk-length", type=int, default=10)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--update-to-data-ratio", type=int, default=5)
    parser.add_argument("--critic-updates-per-actor-update", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--actor-hidden-layers", type=int, default=3)
    parser.add_argument("--critic-hidden-layers", type=int, default=3)
    parser.add_argument("--actor-fixed-std", type=float, default=0.05)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grad-clip-norm", type=float, default=10.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--ref-dropout-min", type=float, default=0.1)
    parser.add_argument("--ref-dropout-max", type=float, default=0.5)
    parser.add_argument("--ref-dropout-warmup-ratio", type=float, default=0.3)
    parser.add_argument("--target-policy-noise", type=float, default=0.2)
    parser.add_argument("--target-noise-clip", type=float, default=0.5)
    parser.add_argument("--action-norm-clip", type=float, default=5.0)
    parser.add_argument("--reward-success-terminal", type=float, default=1.0)
    parser.add_argument("--reward-failure-terminal", type=float, default=0.0)
    parser.add_argument("--reward-nonterminal", type=float, default=0.0)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    args = build_parser().parse_args()
    policy_cfg = RLTPolicyConfig(
        chunk_length=args.chunk_length,
        stride=args.stride,
        gamma=args.gamma,
        tau=args.tau,
        update_to_data_ratio=args.update_to_data_ratio,
        critic_updates_per_actor_update=args.critic_updates_per_actor_update,
        hidden_dim=args.hidden_dim,
        actor_hidden_layers=args.actor_hidden_layers,
        critic_hidden_layers=args.critic_hidden_layers,
        actor_fixed_std=args.actor_fixed_std,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        grad_clip_norm=args.grad_clip_norm,
        beta=args.beta,
        ref_dropout_min=args.ref_dropout_min,
        ref_dropout_max=args.ref_dropout_max,
        ref_dropout_warmup_ratio=args.ref_dropout_warmup_ratio,
        target_policy_noise=args.target_policy_noise,
        target_noise_clip=args.target_noise_clip,
        action_norm_clip=args.action_norm_clip,
        reward_success_terminal=args.reward_success_terminal,
        reward_failure_terminal=args.reward_failure_terminal,
        reward_nonterminal=args.reward_nonterminal,
    )
    cfg = RLTTrainingConfig(
        paths=RLTPathsConfig(
            dataset_root=args.dataset_root,
            dataset_repo_id=args.dataset_repo_id,
            base_policy_path=args.base_policy_path,
            token_checkpoint=args.token_checkpoint,
            policy_output_dir=args.output_dir,
            stats_path=args.stats_path,
        ),
        token=RLTTokenConfig(),
        policy=policy_cfg,
        device=args.device,
        log_every_steps=args.log_every_steps,
        task_filter=args.task_filter,
        replay_materialize_batch_size=args.replay_materialize_batch_size,
        seed=args.seed,
    )
    train_rlt_policy(cfg)


if __name__ == "__main__":
    main()

