#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lerobot.rlt.configuration_rlt import (
    RLTPathsConfig,
    RLTPolicyConfig,
    RLTTokenConfig,
    RLTTrainingConfig,
    RLTWandbConfig,
)
from lerobot.rlt.train_token import train_rl_token


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RL Token encoder-decoder.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # torchrun may pass --local-rank; we accept it for compatibility and use env vars in train loop.
    parser.add_argument("--local-rank", dest="local_rank", type=int, default=0)
    parser.add_argument("--dataset.root", dest="dataset_root", type=Path, required=True)
    parser.add_argument("--dataset.repo_id", dest="dataset_repo_id", type=str, required=True)
    parser.add_argument("--base-policy-path", type=str, required=True)
    parser.add_argument("--stats-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rlt/token"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every-steps", type=int, default=1000)
    parser.add_argument("--log-every-steps", type=int, default=50)
    parser.add_argument("--task-filter", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--d-model", type=int, default=2048)
    parser.add_argument("--num-encoder-layers", type=int, default=3)
    parser.add_argument("--num-decoder-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--dim-feedforward", type=int, default=4096)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-steps", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--keep-language-embeddings", action="store_true")
    parser.add_argument("--wandb-enable", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="lerobot-rlt")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-notes", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default=None)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    args = build_parser().parse_args()
    token_cfg = RLTTokenConfig(
        d_model=args.d_model,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        num_heads=args.num_heads,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        token_batch_size=args.batch_size,
        token_train_steps=args.train_steps,
        token_lr=args.lr,
        token_weight_decay=args.weight_decay,
        token_grad_clip_norm=args.grad_clip_norm,
        token_warmup_steps=args.warmup_steps,
        drop_language_embeddings=not args.keep_language_embeddings,
    )
    cfg = RLTTrainingConfig(
        paths=RLTPathsConfig(
            dataset_root=args.dataset_root,
            dataset_repo_id=args.dataset_repo_id,
            base_policy_path=args.base_policy_path,
            token_output_dir=args.output_dir,
            stats_path=args.stats_path,
        ),
        token=token_cfg,
        policy=RLTPolicyConfig(),
        device=args.device,
        num_workers=args.num_workers,
        save_every_steps=args.save_every_steps,
        log_every_steps=args.log_every_steps,
        task_filter=args.task_filter,
        seed=args.seed,
        wandb=RLTWandbConfig(
            enable=args.wandb_enable,
            project=args.wandb_project,
            entity=args.wandb_entity,
            notes=args.wandb_notes,
            run_name=args.wandb_run_name,
            mode=args.wandb_mode,
        ),
    )
    train_rl_token(cfg)


if __name__ == "__main__":
    main()

