#!/usr/bin/env python

"""Visualize RISE value checkpoints trained with lerobot_value_rise_train."""

from __future__ import annotations

import logging
from pathlib import Path
from pprint import pformat
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.value_rise_viz import ValueRiseVizPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.datasets.trajectory_typed_dataset import resolve_sampler_episode_indices
from lerobot.policies.factory import make_pre_post_processors
from lerobot.scripts.value_infer_viz import _export_overlay_videos, _resolve_infer_episodes
from lerobot.utils.checkpoint_utils import resolve_pretrained_model_dir
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import has_method, init_logging, inside_slurm
from lerobot.values.rise.configuration_rise import RiseValueConfig  # noqa: F401 - register subclass
from lerobot.values.rise.modeling_rise import (
    RISE_EPISODE_LENGTH_KEY,
    RISE_FRAME_INDEX_PROGRESS_KEY,
    RiseValuePolicy,
)
from lerobot.values.rise.processor_rise import resolve_rise_norm_stats


def compute_progress_targets(
    frame_progress: np.ndarray,
    episode_length: np.ndarray,
    *,
    exist_negative_progress: bool,
) -> np.ndarray:
    """Match training progress targets in PI0Pytorch.forward."""
    length = np.where(episode_length > 0, episode_length, 1.0)
    ratio = frame_progress / length
    if exist_negative_progress:
        return np.clip(ratio, -1.0, 1.0).astype(np.float32)
    return np.clip(ratio, 0.0, 1.0).astype(np.float32)


def _attach_columns_to_dataset(
    dataset,
    *,
    absolute_indices: np.ndarray,
    value_field: str,
    advantage_field: str,
    indicator_field: str,
    predicted_values: np.ndarray,
) -> None:
    raw_dataset = dataset.hf_dataset.with_format(None)
    all_indices = np.asarray(raw_dataset["index"], dtype=np.int64).reshape(-1)
    num_frames = len(all_indices)

    value_lookup = dict(zip(absolute_indices.tolist(), predicted_values.astype(np.float32).tolist()))
    full_values = np.array(
        [value_lookup.get(int(idx), np.nan) for idx in all_indices],
        dtype=np.float32,
    )
    full_advantages = np.zeros(num_frames, dtype=np.float32)
    full_indicators = np.zeros(num_frames, dtype=np.int64)

    columns = {
        value_field: full_values,
        advantage_field: full_advantages,
        indicator_field: full_indicators,
    }

    for field, values in columns.items():
        if field in dataset.hf_dataset.column_names:
            dataset.hf_dataset = dataset.hf_dataset.remove_columns([field])
        dataset.hf_dataset = dataset.hf_dataset.add_column(field, values.tolist())


def _create_accelerator(
    cfg: ValueRiseVizPipelineConfig,
    accelerator: Accelerator | None,
) -> Accelerator:
    if accelerator is not None:
        return accelerator

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    force_cpu = cfg.runtime.device == "cpu"
    return Accelerator(step_scheduler_with_optimizer=False, kwargs_handlers=[ddp_kwargs], cpu=force_cpu)


def _init_runtime(
    cfg: ValueRiseVizPipelineConfig,
    accelerator: Accelerator,
) -> tuple[Path, torch.device]:
    if accelerator.is_main_process:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    log_file = cfg.output_dir / "rise_value_viz.log" if accelerator.is_main_process else None
    init_logging(log_file=log_file, file_level="INFO", accelerator=accelerator)

    if accelerator.is_main_process:
        logging.info(pformat(cfg.to_dict()))

    if cfg.seed is not None:
        set_seed(cfg.seed, accelerator=accelerator)

    device = accelerator.device
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available but runtime.device='cuda'.")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    return cfg.output_dir, device


def _load_dataset_distributed(cfg: ValueRiseVizPipelineConfig, accelerator: Accelerator):
    if accelerator.is_main_process:
        dataset = make_dataset(cfg)
        if cfg.download_videos and hasattr(dataset, "download"):
            dataset.download(download_videos=True)
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        dataset = make_dataset(cfg)
    return dataset


def run_value_rise_viz_pipeline(
    cfg: ValueRiseVizPipelineConfig,
    accelerator: Accelerator | None = None,
) -> dict[str, Any]:
    cfg.validate()

    accelerator = _create_accelerator(cfg, accelerator)
    output_dir, device = _init_runtime(cfg, accelerator)

    pretrained_dir = resolve_pretrained_model_dir(
        checkpoint_path=cfg.inference.checkpoint_path,
        checkpoint_ref=cfg.inference.checkpoint_ref,
    )
    if accelerator.is_main_process:
        logging.info("Resolved RISE checkpoint: %s", pretrained_dir)

    value_cfg = PreTrainedConfig.from_pretrained(pretrained_dir)
    if not isinstance(value_cfg, RiseValueConfig):
        raise ValueError(
            f"Checkpoint config must be type='rise', got {type(value_cfg).__name__}. "
            f"Resolved path: {pretrained_dir}"
        )
    if cfg.value.norm_stats_path is not None:
        value_cfg.norm_stats_path = cfg.value.norm_stats_path
    if cfg.rename_map:
        merged = dict(value_cfg.dataset_rename_map)
        merged.update(cfg.rename_map)
        value_cfg.dataset_rename_map = merged
    value_cfg.value_TD_learning = False
    value_cfg.device = device.type
    cfg.value = value_cfg
    if accelerator.is_main_process:
        logging.info("RISE viz: disabled TD learning and target network for inference.")

    logging.info("Loading dataset")
    dataset = _load_dataset_distributed(cfg, accelerator)

    value_model = RiseValuePolicy.from_pretrained(pretrained_dir, config=value_cfg)
    value_model.eval()

    value_raw_batch_hook = None
    if has_method(value_model, "build_training_raw_batch_hook"):
        value_raw_batch_hook = value_model.build_training_raw_batch_hook(
            dataset=dataset,
            targets_cfg=cfg.targets,
        )

    if resolve_rise_norm_stats(cfg.value, dataset.meta.stats) is None:
        raise ValueError(
            "RISE value visualization requires normalization stats. Provide '--value.norm_stats_path' "
            "or use a dataset whose meta/stats.json includes q01/q99 for observation.state and action."
        )

    preprocessor, _ = make_pre_post_processors(
        policy_cfg=cfg.value,
        pretrained_path=None,
        dataset_stats=dataset.meta.stats,
    )

    sampler_episodes = resolve_sampler_episode_indices(dataset)
    if sampler_episodes is not None:
        available_episodes = sorted(sampler_episodes)
    elif dataset.episodes is not None:
        available_episodes = sorted(dataset.episodes)
    else:
        available_episodes = list(range(dataset.meta.total_episodes))

    infer_episodes = _resolve_infer_episodes(
        available_episodes=available_episodes,
        viz_episodes=cfg.viz.episodes,
        viz_num=cfg.viz.num,
        seed=cfg.seed,
        total_episodes=dataset.meta.total_episodes,
    )
    if infer_episodes is not None and accelerator.is_main_process:
        logging.info(
            "Restricting inference to %d episodes: %s",
            len(infer_episodes),
            infer_episodes,
        )

    if infer_episodes is not None:
        sampler = EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            episode_indices_to_use=infer_episodes,
            shuffle=False,
        )
        shuffle = False
    else:
        episode_indices_to_use = resolve_sampler_episode_indices(dataset)
        if episode_indices_to_use is not None:
            sampler = EpisodeAwareSampler(
                dataset.meta.episodes["dataset_from_index"],
                dataset.meta.episodes["dataset_to_index"],
                episode_indices_to_use=episode_indices_to_use,
                shuffle=False,
            )
            shuffle = False
        else:
            sampler = None
            shuffle = not cfg.dataset.streaming

    dataloader = DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        pin_memory=device.type == "cuda",
        drop_last=False,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )

    raw_frames = dataset.hf_dataset.with_format(None)
    all_absolute_indices = np.asarray(raw_frames["index"], dtype=np.int64)
    episode_indices_all = np.asarray(raw_frames["episode_index"], dtype=np.int64).reshape(-1)
    if infer_episodes is not None:
        infer_episode_set = set(infer_episodes)
        infer_frame_mask = np.isin(episode_indices_all, list(infer_episode_set))
        absolute_indices = all_absolute_indices[infer_frame_mask]
    else:
        absolute_indices = all_absolute_indices

    frame_count = len(absolute_indices)
    if frame_count == 0:
        raise ValueError("Dataset has no frames.")

    value_model, dataloader = accelerator.prepare(value_model, dataloader)

    if accelerator.is_main_process:
        max_abs_index = int(np.max(absolute_indices))
        prediction_lookup = np.zeros(max_abs_index + 1, dtype=np.float32)
        prediction_seen = np.zeros(max_abs_index + 1, dtype=np.bool_)
        progress_lookup = np.zeros(max_abs_index + 1, dtype=np.float32)
        progress_seen = np.zeros(max_abs_index + 1, dtype=np.bool_)
        logging.info(
            "Start RISE value visualization inference | world_size=%d batches=%d batch_size=%d (per device)",
            accelerator.num_processes,
            len(dataloader),
            cfg.batch_size,
        )
    else:
        max_abs_index = None
        prediction_lookup = None
        prediction_seen = None
        progress_lookup = None
        progress_seen = None

    batch_cnt = 0
    eval_iter = tqdm(
        dataloader,
        desc="RISE value inference",
        total=len(dataloader),
        leave=False,
        disable=(not accelerator.is_main_process) or inside_slurm(),
    )

    with torch.no_grad():
        for raw_batch in eval_iter:
            batch_cnt += 1
            if cfg.max_batches is not None and batch_cnt > cfg.max_batches:
                break

            if value_raw_batch_hook is not None:
                raw_batch = value_raw_batch_hook(raw_batch, batch_cnt)

            batch_indices = raw_batch["index"]
            if not isinstance(batch_indices, Tensor):
                batch_indices = torch.as_tensor(batch_indices)
            batch_indices = batch_indices.to(device=device, dtype=torch.long, non_blocking=True)

            progress_targets_tensor: Tensor | None = None
            if RISE_FRAME_INDEX_PROGRESS_KEY in raw_batch and RISE_EPISODE_LENGTH_KEY in raw_batch:
                frame_progress = raw_batch[RISE_FRAME_INDEX_PROGRESS_KEY]
                episode_length = raw_batch[RISE_EPISODE_LENGTH_KEY]
                if not isinstance(frame_progress, Tensor):
                    frame_progress = torch.as_tensor(frame_progress, dtype=torch.float32)
                if not isinstance(episode_length, Tensor):
                    episode_length = torch.as_tensor(episode_length, dtype=torch.float32)

                progress_np = frame_progress.detach().cpu().numpy().astype(np.float32).reshape(-1)
                length_np = episode_length.detach().cpu().numpy().astype(np.float32).reshape(-1)
                targets_np = compute_progress_targets(
                    progress_np,
                    length_np,
                    exist_negative_progress=cfg.value.exist_negative_progress,
                )
                progress_targets_tensor = torch.as_tensor(
                    targets_np,
                    device=device,
                    dtype=torch.float32,
                )

            processed_batch = preprocessor(raw_batch)
            with accelerator.autocast():
                predicted_value = accelerator.unwrap_model(value_model).predict_value(processed_batch)

            gathered_idx = accelerator.gather_for_metrics(batch_indices)
            gathered_val = accelerator.gather_for_metrics(predicted_value)
            gathered_prog = (
                accelerator.gather_for_metrics(progress_targets_tensor)
                if progress_targets_tensor is not None
                else None
            )

            if accelerator.is_main_process:
                idx_np = gathered_idx.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
                val_np = gathered_val.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
                prediction_lookup[idx_np] = val_np
                prediction_seen[idx_np] = True

                if gathered_prog is not None:
                    prog_np = gathered_prog.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
                    progress_lookup[idx_np] = prog_np
                    progress_seen[idx_np] = True

    accelerator.wait_for_everyone()

    if not accelerator.is_main_process:
        result: dict[str, Any] = {
            "main_process": False,
            "world_size": int(accelerator.num_processes),
        }
        accelerator.end_training()
        return result

    if prediction_lookup is None or prediction_seen is None:
        raise RuntimeError("Prediction buffers unexpectedly missing on main process.")

    missing_mask = ~prediction_seen[absolute_indices]
    if bool(np.any(missing_mask)):
        missing_count = int(np.sum(missing_mask))
        raise RuntimeError(f"Inference is missing predictions for {missing_count} frames.")

    predicted_values = prediction_lookup[absolute_indices]
    logging.info(
        "Predicted value stats | min=%.6f max=%.6f mean=%.6f std=%.6f",
        float(np.min(predicted_values)),
        float(np.max(predicted_values)),
        float(np.mean(predicted_values)),
        float(np.std(predicted_values)),
    )

    progress_mae: float | None = None
    if cfg.compute_progress_mae and progress_lookup is not None and progress_seen is not None:
        if bool(np.any(~progress_seen[absolute_indices])):
            logging.warning("Progress targets missing for some frames; MAE uses seen frames only.")
        seen = progress_seen[absolute_indices]
        if bool(np.any(seen)):
            progress_targets = progress_lookup[absolute_indices][seen]
            progress_preds = predicted_values[seen]
            progress_mae = float(np.mean(np.abs(progress_preds - progress_targets)))
            logging.info("Average Value Prediction MAE (progress target): %.4f", progress_mae)

    _attach_columns_to_dataset(
        dataset,
        absolute_indices=absolute_indices,
        value_field=cfg.value_field,
        advantage_field=cfg.advantage_field,
        indicator_field=cfg.indicator_field,
        predicted_values=predicted_values,
    )

    viz_outputs: list[str] = []
    if cfg.viz.enable:
        viz_output_dir = output_dir / "viz"
        viz_episodes_arg = (
            ",".join(str(ep) for ep in infer_episodes)
            if infer_episodes is not None
            else cfg.viz.episodes
        )
        written_videos = _export_overlay_videos(
            dataset=dataset,
            value_field=cfg.value_field,
            advantage_field=cfg.advantage_field,
            indicator_field=cfg.indicator_field,
            viz_episodes=viz_episodes_arg,
            video_key=cfg.viz.video_key,
            video_keys=cfg.viz.video_keys,
            output_dir=viz_output_dir,
            overwrite=cfg.viz.overwrite,
            vcodec=cfg.viz.vcodec,
            frame_storage_mode=cfg.viz.frame_storage_mode,
            smooth_window=cfg.viz.smooth_window,
            viz_num=None,
            seed=cfg.seed,
            episode_trajectory_types=getattr(dataset, "episode_trajectory_types", None),
            fixed_episodes=infer_episodes,
        )
        logging.info("Exported %d overlay videos to %s", len(written_videos), viz_output_dir)
        viz_outputs = [str(path) for path in written_videos]

    result = {
        "main_process": True,
        "world_size": int(accelerator.num_processes),
        "checkpoint": str(pretrained_dir),
        "num_frames": int(frame_count),
        "num_episodes": len(infer_episodes) if infer_episodes is not None else dataset.meta.total_episodes,
        "infer_episodes": infer_episodes,
        "progress_mae": progress_mae,
        "viz_outputs": viz_outputs,
        "output_dir": str(output_dir),
    }

    accelerator.wait_for_everyone()
    accelerator.end_training()
    return result


@parser.wrap()
def value_rise_viz(cfg: ValueRiseVizPipelineConfig) -> dict[str, Any]:
    return run_value_rise_viz_pipeline(cfg)


def main():
    register_third_party_plugins()
    value_rise_viz()


if __name__ == "__main__":
    main()
