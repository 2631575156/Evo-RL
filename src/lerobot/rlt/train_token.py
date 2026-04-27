from __future__ import annotations

import itertools
import logging
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.rlt.checkpointing import save_token_checkpoint
from lerobot.rlt.configuration_rlt import RLTTrainingConfig, dataclass_to_dict
from lerobot.rlt.pi05_features import extract_pi05_vlm_final_embeddings, load_pi05_bundle
from lerobot.rlt.token_module import RLTokenModule

logger = logging.getLogger(__name__)


def _get_dist_info() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return world_size > 1, world_size, rank, local_rank


def _resolve_device(cfg_device: str | None, *, is_distributed: bool, local_rank: int) -> str | None:
    if cfg_device is None:
        if torch.cuda.is_available():
            return f"cuda:{local_rank}" if is_distributed else "cuda"
        return "cpu"
    if is_distributed and cfg_device.startswith("cuda"):
        return f"cuda:{local_rank}"
    return cfg_device


def _mean_reduce(value: torch.Tensor, *, is_distributed: bool) -> torch.Tensor:
    if not is_distributed:
        return value
    reduced = value.detach().clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= dist.get_world_size()
    return reduced


def _cosine_with_warmup(optimizer, *, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi)).item())

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _filter_tasks(dataset: LeRobotDataset, task_filter: str | None) -> list[int] | None:
    if task_filter is None:
        tasks_table = getattr(dataset.meta, "tasks", None)
        tasks = [] if tasks_table is None else list(tasks_table.index)
        if len(tasks) > 1:
            raise ValueError("Dataset has multiple tasks; please pass --task-filter for one fixed RLT task.")
        return None
    indices = [idx for idx in range(len(dataset)) if str(dataset[idx].get("task", "")) == task_filter]
    if not indices:
        raise ValueError(f"No frames match --task-filter={task_filter!r}")
    return indices


def train_rl_token(cfg: RLTTrainingConfig) -> Path:
    is_distributed, world_size, rank, local_rank = _get_dist_info()
    if is_distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
    is_main_process = rank == 0
    device_override = _resolve_device(cfg.device, is_distributed=is_distributed, local_rank=local_rank)
    if device_override is not None and device_override.startswith("cuda"):
        torch.cuda.set_device(local_rank if is_distributed else torch.device(device_override).index or 0)

    try:
        torch.manual_seed(cfg.seed + rank)
        dataset = LeRobotDataset(cfg.paths.dataset_repo_id, root=cfg.paths.dataset_root)
        indices = _filter_tasks(dataset, cfg.task_filter)
        if indices is not None:
            dataset = torch.utils.data.Subset(dataset, indices)

        base_policy, preprocessor, _postprocessor, device = load_pi05_bundle(
            cfg.paths.base_policy_path,
            device=device_override,
            stats_path=cfg.paths.stats_path,
        )
        token_module = RLTokenModule(cfg.token).to(device)
        if is_distributed:
            ddp_kwargs = {"find_unused_parameters": False}
            if torch.device(device).type == "cuda":
                ddp_kwargs["device_ids"] = [local_rank]
                ddp_kwargs["output_device"] = local_rank
            token_module = DDP(token_module, **ddp_kwargs)
        module_for_train = token_module.module if isinstance(token_module, DDP) else token_module

        optimizer = torch.optim.AdamW(
            token_module.parameters(),
            lr=cfg.token.token_lr,
            weight_decay=cfg.token.token_weight_decay,
        )
        scheduler = _cosine_with_warmup(
            optimizer,
            warmup_steps=cfg.token.token_warmup_steps,
            total_steps=cfg.token.token_train_steps,
        )

        sampler = None
        if is_distributed:
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True, seed=cfg.seed)
        loader = DataLoader(
            dataset,
            batch_size=cfg.token.token_batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=torch.device(device).type == "cuda",
            drop_last=True,
        )
        if len(loader) == 0:
            raise RuntimeError("Token training DataLoader is empty.")
        iterator = itertools.cycle(loader)

        output_dir = cfg.paths.token_output_dir or Path("outputs/rlt/token")
        last_path = output_dir / "checkpoints" / "last" / "rlt_token.pt"
        wandb_run = None
        if cfg.wandb.enable and is_main_process:
            os.environ["WANDB_SILENT"] = "True"
            import wandb

            wandb_mode = cfg.wandb.mode if cfg.wandb.mode in ["online", "offline", "disabled"] else "online"
            wandb_run = wandb.init(
                project=cfg.wandb.project,
                entity=cfg.wandb.entity,
                name=cfg.wandb.run_name,
                notes=cfg.wandb.notes,
                dir=str(output_dir),
                config=dataclass_to_dict(cfg),
                save_code=False,
                job_type="rlt_token_train",
                mode=wandb_mode,
            )
            logger.info("W&B sync enabled. Track run at: %s", wandb_run.get_url())
        elif is_main_process:
            logger.info("W&B sync disabled. Logs will be saved locally.")

        token_module.train()
        for step in range(1, cfg.token.token_train_steps + 1):
            batch = next(iterator)
            processed = preprocessor(batch)
            with torch.inference_mode():
                z, pad_mask = extract_pi05_vlm_final_embeddings(
                    base_policy,
                    processed,
                    drop_language_embeddings=cfg.token.drop_language_embeddings,
                )
            pred_z, z_target, valid = token_module(z, pad_mask=pad_mask)
            loss_per_token = (pred_z - z_target).pow(2).mean(dim=-1)
            if valid is None:
                loss = loss_per_token.mean()
            else:
                valid_f = valid.float()
                loss = (loss_per_token * valid_f).sum() / valid_f.sum().clamp_min(1.0)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module_for_train.parameters(), cfg.token.token_grad_clip_norm)
            optimizer.step()
            scheduler.step()

            if step % cfg.log_every_steps == 0 or step == 1:
                lr = optimizer.param_groups[0]["lr"]
                mean_loss = _mean_reduce(loss, is_distributed=is_distributed)
                if is_main_process:
                    logger.info(
                        "rlt-token-train step=%d/%d loss=%.6f lr=%.3e world_size=%d",
                        step,
                        cfg.token.token_train_steps,
                        mean_loss.item(),
                        lr,
                        world_size,
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "train/loss": float(mean_loss.item()),
                                "train/lr": float(lr),
                                "train/step": int(step),
                                "train/world_size": int(world_size),
                            },
                            step=step,
                        )
            if step % cfg.save_every_steps == 0 and is_main_process:
                save_token_checkpoint(last_path, module_for_train, cfg.token, step=step)

        if is_main_process:
            save_token_checkpoint(last_path, module_for_train, cfg.token, step=cfg.token.token_train_steps)
            logger.info("Saved RL token checkpoint to %s", last_path)
            if wandb_run is not None:
                wandb_run.finish()
        return last_path
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()

