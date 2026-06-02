#!/usr/bin/env python

"""Train RISE π0.5 value models with Evo-RL datasets and accelerate."""

import datetime as dt
import logging
import os
import time
from contextlib import nullcontext
from pprint import pformat
from typing import Any

import torch
from accelerate import Accelerator
from termcolor import colored
from torch.optim import Optimizer

from lerobot.configs import parser
from lerobot.configs.value_train import ValueTrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.datasets.trajectory_typed_dataset import resolve_sampler_episode_indices
from lerobot.datasets.utils import cycle
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.rl.wandb_utils import WandBLogger
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.utils.utils import format_big_number, has_method, init_logging
from lerobot.values.rise.configuration_rise import RiseValueConfig  # noqa: F401 - register subclass
from lerobot.values.rise.modeling_rise import is_rise_value_checkpoint
from lerobot.values.rise.processor_rise import resolve_rise_norm_stats


def update_policy(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: Any,
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: Accelerator,
    lr_scheduler=None,
    lock=None,
) -> tuple[MetricsTracker, dict]:
    start_time = time.perf_counter()
    policy.train()

    with accelerator.autocast():
        loss, output_dict = policy.forward(batch)

    accelerator.backward(loss)

    if grad_clip_norm > 0:
        grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), float("inf"), error_if_nonfinite=False
        )

    with lock if lock is not None else nullcontext():
        optimizer.step()

    optimizer.zero_grad()

    if lr_scheduler is not None:
        lr_scheduler.step()

    if has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
        accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()

    train_metrics.loss = loss.item()
    train_metrics.grad_norm = grad_norm.item()
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict


@parser.wrap()
def value_rise_train(
    cfg: ValueTrainPipelineConfig,
    accelerator: Accelerator | None = None,
):
    cfg.validate()
    if cfg.value.type != "rise":
        raise ValueError("lerobot_value_rise_train requires '--value.type=rise'.")

    if accelerator is None:
        from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs

        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        kwargs_handlers = [ddp_kwargs]

        dist_timeout_seconds = os.environ.get("DIST_TIMEOUT_SECONDS", "").strip()
        if dist_timeout_seconds:
            try:
                timeout_seconds = int(dist_timeout_seconds)
                if timeout_seconds <= 0:
                    raise ValueError
            except ValueError:
                logging.warning(
                    "Ignoring invalid DIST_TIMEOUT_SECONDS=%r; expected a positive integer.",
                    dist_timeout_seconds,
                )
            else:
                kwargs_handlers.append(
                    InitProcessGroupKwargs(timeout=dt.timedelta(seconds=timeout_seconds))
                )

        force_cpu = cfg.value.device == "cpu"
        accelerator = Accelerator(
            step_scheduler_with_optimizer=False,
            kwargs_handlers=kwargs_handlers,
            cpu=force_cpu,
        )

    init_logging(accelerator=accelerator)
    is_main_process = accelerator.is_main_process

    if is_main_process:
        logging.info(pformat(cfg.to_dict()))

    if cfg.wandb.enable and cfg.wandb.project and is_main_process:
        wandb_logger = WandBLogger(cfg)
    else:
        wandb_logger = None
        if is_main_process:
            logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    if cfg.seed is not None:
        set_seed(cfg.seed, accelerator=accelerator)

    device = accelerator.device
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    if is_main_process:
        logging.info("Creating dataset")
        dataset = make_dataset(cfg)

    accelerator.wait_for_everyone()

    if not is_main_process:
        dataset = make_dataset(cfg)

    if is_main_process:
        logging.info("Creating RISE value model")
    value_model = make_policy(
        cfg=cfg.value,
        ds_meta=dataset.meta,
        rename_map=cfg.rename_map,
    )

    if cfg.value.pretrained_path and not cfg.resume and is_main_process:
        logging.info("Initializing RISE target network from pretrained weights.")
        unwrapped = value_model
        td_start_step = getattr(cfg.value, "td_start_step", 0)
        if (
            hasattr(unwrapped, "pi0")
            and getattr(unwrapped.pi0, "TD_learning", False)
            and td_start_step == 0
        ):
            if getattr(unwrapped.pi0, "target_model", None) is None:
                unwrapped.pi0.init_target_model()

    value_raw_batch_hook = None
    if has_method(value_model, "build_training_raw_batch_hook"):
        value_raw_batch_hook = value_model.build_training_raw_batch_hook(
            dataset=dataset,
            targets_cfg=cfg.targets,
        )
        if is_main_process:
            logging.info("Using RISE raw-batch metadata hook.")

    accelerator.wait_for_everyone()

    processor_kwargs: dict[str, Any] = {}
    postprocessor_kwargs: dict[str, Any] = {}
    if (cfg.value.pretrained_path and not cfg.resume) or not cfg.value.pretrained_path:
        processor_kwargs["dataset_stats"] = dataset.meta.stats

    resolved_norm_stats = resolve_rise_norm_stats(cfg.value, dataset.meta.stats)
    if resolved_norm_stats is None:
        raise ValueError(
            "RISE value training requires normalization stats. Provide '--value.norm_stats_path' "
            "or use a dataset whose meta/stats.json includes q01/q99 for observation.state and action."
        )

    processor_pretrained_path = None
    if cfg.value.pretrained_path is not None and is_rise_value_checkpoint(cfg.value.pretrained_path):
        processor_pretrained_path = cfg.value.pretrained_path
    elif cfg.value.pretrained_path is not None and is_main_process:
        logging.info(
            "Using '%s' for RISE weight initialization only; building RISE processors from dataset stats.",
            cfg.value.pretrained_path,
        )

    if processor_pretrained_path is not None:
        processor_kwargs["preprocessor_overrides"] = {
            "device_processor": {"device": device.type},
            "rise_quantile_normalize": {"norm_stats": resolved_norm_stats},
        }
        postprocessor_kwargs["postprocessor_overrides"] = {
            "device_processor": {"device": "cpu"},
        }

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.value,
        pretrained_path=processor_pretrained_path,
        **processor_kwargs,
        **postprocessor_kwargs,
    )

    if is_main_process:
        logging.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, value_model)

    step = 0
    if cfg.resume:
        if cfg.checkpoint_path is None:
            raise ValueError("'checkpoint_path' is missing while resume=true.")
        step, optimizer, lr_scheduler = load_training_state(cfg.checkpoint_path, optimizer, lr_scheduler)

    num_learnable_params = sum(p.numel() for p in value_model.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in value_model.parameters())

    if is_main_process:
        logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
        logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
        logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
        logging.info(f"{dataset.num_episodes=}")
        num_processes = accelerator.num_processes
        effective_bs = cfg.batch_size * num_processes
        logging.info(f"Effective batch size: {cfg.batch_size} x {num_processes} = {effective_bs}")
        logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
        logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    episode_indices_to_use = resolve_sampler_episode_indices(dataset)
    if episode_indices_to_use is not None:
        sampler = EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            episode_indices_to_use=episode_indices_to_use,
            shuffle=True,
        )
        shuffle = False
    else:
        sampler = None
        shuffle = not cfg.dataset.streaming

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        pin_memory=device.type == "cuda",
        drop_last=False,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )

    accelerator.wait_for_everyone()
    value_model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        value_model, optimizer, dataloader, lr_scheduler
    )
    dl_iter = cycle(dataloader)

    value_model.train()

    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }

    effective_batch_size = cfg.batch_size * accelerator.num_processes
    train_tracker = MetricsTracker(
        effective_batch_size,
        dataset.num_frames,
        dataset.num_episodes,
        train_metrics,
        initial_step=step,
        accelerator=accelerator,
    )

    if is_main_process:
        logging.info(
            f"Start RISE value training on a fixed dataset, with effective batch size: {effective_batch_size}"
        )
        td_start_step = getattr(cfg.value, "td_start_step", 0)
        if td_start_step > 0:
            logging.info(
                "TD loss curriculum: progress-only for steps 0-%d, then TD+progress from step %d.",
                td_start_step - 1,
                td_start_step,
            )
        if td_start_step >= cfg.steps:
            logging.warning(
                "value.td_start_step=%d >= steps=%d; TD loss will never be enabled.",
                td_start_step,
                cfg.steps,
            )

    logged_first_prompt = False
    td_learning_was_active = step >= getattr(cfg.value, "td_start_step", 0)

    for _ in range(step, cfg.steps):
        start_time = time.perf_counter()
        batch = next(dl_iter)
        if value_raw_batch_hook is not None:
            batch = value_raw_batch_hook(batch, step)

        unwrapped_value = accelerator.unwrap_model(value_model, keep_fp32_wrapper=True)
        td_start_step = getattr(cfg.value, "td_start_step", 0)
        td_learning_active = False
        if has_method(unwrapped_value, "set_td_learning_active"):
            td_learning_active = unwrapped_value.set_td_learning_active(step >= td_start_step)
        if is_main_process and td_learning_active and not td_learning_was_active:
            logging.info(
                "Enabling TD loss at step %d (td_start_step=%d).",
                step,
                td_start_step,
            )
        td_learning_was_active = td_learning_active

        batch = preprocessor(batch)

        if is_main_process and not logged_first_prompt and cfg.value.task_field in batch:
            task_batch = batch[cfg.value.task_field]
            if isinstance(task_batch, str):
                first_prompt = task_batch
            elif len(task_batch) > 0:
                first_prompt = task_batch[0]
            else:
                first_prompt = None
            if first_prompt is not None:
                logging.info("First RISE value prompt:\n%s", first_prompt)
                logged_first_prompt = True

        train_tracker.dataloading_s = time.perf_counter() - start_time

        train_tracker, output_dict = update_policy(
            train_tracker,
            value_model,
            batch,
            optimizer,
            cfg.optimizer.grad_clip_norm,
            accelerator=accelerator,
            lr_scheduler=lr_scheduler,
        )

        step += 1
        train_tracker.step()
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0 and is_main_process
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps

        if is_log_step:
            logging.info(train_tracker)
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_log_dict["td_learning_active"] = float(td_learning_active)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        if cfg.save_checkpoint and is_saving_step:
            if is_main_process:
                logging.info(f"Checkpoint RISE value model after step {step}")
                checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    cfg=cfg,
                    policy=accelerator.unwrap_model(value_model),
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
                update_last_checkpoint(checkpoint_dir)
                if wandb_logger:
                    wandb_logger.log_policy(checkpoint_dir)

            accelerator.wait_for_everyone()

    if is_main_process:
        logging.info("End of RISE value training")

        if cfg.value.push_to_hub:
            unwrapped_value = accelerator.unwrap_model(value_model)
            if cfg.value.use_peft:
                unwrapped_value.push_model_to_hub(cfg, peft_model=unwrapped_value)
            else:
                unwrapped_value.push_model_to_hub(cfg)
            preprocessor.push_to_hub(cfg.value.repo_id)

    accelerator.wait_for_everyone()
    accelerator.end_training()


def main():
    register_third_party_plugins()
    value_rise_train()


if __name__ == "__main__":
    main()
