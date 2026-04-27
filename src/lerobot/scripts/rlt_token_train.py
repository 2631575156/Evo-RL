#!/usr/bin/env python3

from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class
from lerobot.policies.rlt.configuration_rlt import RLTConfig, RLTTokenConfig, save_rlt_config
from lerobot.policies.rlt.pi05_token_hook import extract_pi05_prefix_tokens
from lerobot.policies.rlt.utils import copy_last_checkpoint, make_token_module, save_checkpoint

logger = logging.getLogger(__name__)


class RandomTokenDataset(Dataset):
    def __init__(self, *, length: int, tokens: int, dim: int) -> None:
        self.length = int(length)
        self.tokens = int(tokens)
        self.dim = int(dim)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(index)
        return {
            "rlt_tokens": torch.randn(self.tokens, self.dim, generator=generator),
            "rlt_mask": torch.ones(self.tokens, dtype=torch.bool),
        }


def _move_tensors(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _save_token_checkpoint(
    output_dir: Path,
    step: int,
    module: torch.nn.Module,
    optim: torch.optim.Optimizer,
    cfg: RLTConfig,
) -> None:
    step_dir = output_dir / "checkpoints" / f"step_{step:08d}"
    save_checkpoint(
        step_dir / "rlt_token.pt",
        {"model": module.state_dict(), "optim": optim.state_dict(), "step": step, "config": cfg.to_dict()},
    )
    save_rlt_config(cfg, step_dir / "rlt_config.json")
    copy_last_checkpoint(step_dir, output_dir / "checkpoints" / "last")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RLT token module from frozen PI05 prefix tokens.")
    parser.add_argument("--dataset.repo_id", dest="dataset_repo_id", type=str, default=None)
    parser.add_argument("--dataset.root", dest="dataset_root", type=Path, default=None)
    parser.add_argument("--policy.type", dest="policy_type", type=str, default="pi05")
    parser.add_argument("--policy.pretrained_path", dest="policy_pretrained_path", type=str, default=None)
    parser.add_argument("--token.rl-token-dim", dest="rl_token_dim", type=int, default=2048)
    parser.add_argument("--token.vla-embedding-dim", dest="vla_embedding_dim", type=int, default=2048)
    parser.add_argument("--token.encoder-hidden-dim", dest="encoder_hidden_dim", type=int, default=4096)
    parser.add_argument("--token.encoder-layers", dest="encoder_layers", type=int, default=3)
    parser.add_argument("--token.decoder-layers", dest="decoder_layers", type=int, default=3)
    parser.add_argument("--token.decoder-heads", dest="decoder_heads", type=int, default=8)
    parser.add_argument("--token.decoder-ffn-hidden-dim", dest="decoder_ffn_hidden_dim", type=int, default=4096)
    parser.add_argument("--token.max-reconstruct-tokens", dest="max_reconstruct_tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--save-freq", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Use random token tensors for a fast smoke test.")
    parser.add_argument("--wandb.enable", dest="wandb_enable", type=str, default="false")
    parser.add_argument("--wandb.disable_artifact", dest="wandb_disable_artifact", type=str, default="true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    device = torch.device(args.device)

    token_cfg = RLTTokenConfig(
        vla_embedding_dim=args.vla_embedding_dim,
        rl_token_dim=args.rl_token_dim,
        encoder_hidden_dim=args.encoder_hidden_dim,
        encoder_layers=args.encoder_layers,
        decoder_layers=args.decoder_layers,
        decoder_heads=args.decoder_heads,
        decoder_ffn_hidden_dim=args.decoder_ffn_hidden_dim,
        max_reconstruct_tokens=args.max_reconstruct_tokens,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        steps=args.steps,
        save_freq=args.save_freq,
        grad_clip_norm=args.grad_clip_norm,
    )
    cfg = RLTConfig(token=token_cfg)
    module = make_token_module(token_cfg).to(device)
    optim = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    policy = None
    if args.dry_run:
        dataset: Dataset = RandomTokenDataset(length=max(args.batch_size * 4, 32), tokens=128, dim=args.vla_embedding_dim)
    else:
        if args.dataset_repo_id is None or args.policy_pretrained_path is None:
            raise ValueError("--dataset.repo_id and --policy.pretrained_path are required unless --dry-run is set.")
        dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
        policy_cfg = PreTrainedConfig.from_pretrained(args.policy_pretrained_path)
        policy_cls = get_policy_class(args.policy_type)
        policy = policy_cls.from_pretrained(pretrained_name_or_path=args.policy_pretrained_path, config=policy_cfg)
        policy.to(device).eval()
        for param in policy.parameters():
            param.requires_grad_(False)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    infinite_loader = itertools.cycle(loader)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_rlt_config(cfg, args.output_dir / "rlt_config.json")

    module.train()
    for step in range(1, args.steps + 1):
        batch = _move_tensors(next(infinite_loader), device)
        if args.dry_run:
            tokens = batch["rlt_tokens"]
            mask = batch["rlt_mask"]
        else:
            # 这里复用 PI05 前缀路径，只训练 RLT token module，不反传 VLA。
            tokens, mask = extract_pi05_prefix_tokens(policy, batch)

        loss = module.reconstruction_loss(tokens, mask)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), args.grad_clip_norm)
        optim.step()

        if step == 1 or step % 20 == 0:
            logger.info("step=%d loss=%.6f", step, float(loss.detach()))
        if step % args.save_freq == 0 or step == args.steps:
            _save_token_checkpoint(args.output_dir, step, module, optim, cfg)

    logger.info("RLT token training finished: %s", args.output_dir)


if __name__ == "__main__":
    main()
