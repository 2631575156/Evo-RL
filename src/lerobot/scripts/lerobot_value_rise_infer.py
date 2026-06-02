#!/usr/bin/env python

"""Run RISE value inference and write value/advantage/indicator back to the dataset."""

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
from lerobot.configs.value_rise_infer import ValueRiseInferPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.datasets.trajectory_typed_dataset import resolve_sampler_episode_indices
from lerobot.policies.factory import make_pre_post_processors
from lerobot.scripts.lerobot_value_infer import _set_infer_logger_levels
from lerobot.scripts.lerobot_value_rise_viz import (
    apply_rise_viz_value_cli_overrides,
    compute_rise_action_advantages_for_dataset,
)
from lerobot.scripts.value_annotate_utils import (
    binarize_advantages,
    compute_task_thresholds,
    write_columns_in_place,
)
from lerobot.utils.checkpoint_utils import resolve_pretrained_model_dir
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import has_method, init_logging, inside_slurm, tensor_to_numpy_f32
from lerobot.values.rise.configuration_rise import RiseValueConfig  # noqa: F401 - register subclass
from lerobot.values.rise.modeling_rise import RiseValuePolicy
from lerobot.values.rise.processor_rise import resolve_rise_norm_stats


def _create_accelerator(
    cfg: ValueRiseInferPipelineConfig,
    accelerator: Accelerator | None,
) -> Accelerator:
    if accelerator is not None:
        return accelerator

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    force_cpu = cfg.runtime.device == "cpu"
    return Accelerator(step_scheduler_with_optimizer=False, kwargs_handlers=[ddp_kwargs], cpu=force_cpu)


def _init_runtime(
    cfg: ValueRiseInferPipelineConfig,
    accelerator: Accelerator,
) -> tuple[Path, torch.device]:
    output_dir = cfg.output_dir / "value"
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    log_file = output_dir / "rise_value_infer.log" if accelerator.is_main_process else None
    init_logging(log_file=log_file, file_level="INFO", accelerator=accelerator)
    _set_infer_logger_levels()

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

    return output_dir, device


def _load_dataset_distributed(cfg: ValueRiseInferPipelineConfig, accelerator: Accelerator):
    if accelerator.is_main_process:
        dataset = make_dataset(cfg)
        if cfg.download_videos and hasattr(dataset, "download"):
            dataset.download(download_videos=True)
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        dataset = make_dataset(cfg)
    return dataset


def run_value_rise_infer_pipeline(
    cfg: ValueRiseInferPipelineConfig,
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

    cli_value = cfg.value
    value_cfg = PreTrainedConfig.from_pretrained(pretrained_dir)
    if not isinstance(value_cfg, RiseValueConfig):
        raise ValueError(
            f"Checkpoint config must be type='rise', got {type(value_cfg).__name__}. "
            f"Resolved path: {pretrained_dir}"
        )
    override_logs = apply_rise_viz_value_cli_overrides(value_cfg, cli_value)
    if cfg.rename_map:
        merged = dict(value_cfg.dataset_rename_map)
        merged.update(cfg.rename_map)
        value_cfg.dataset_rename_map = merged
    value_cfg.value_TD_learning = False
    value_cfg.device = device.type
    cfg.value = value_cfg
    if accelerator.is_main_process:
        logging.info("RISE infer: disabled TD learning and target network for inference.")
        for line in override_logs:
            logging.info("RISE infer config: %s", line)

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
            "RISE value inference requires normalization stats. Provide '--value.norm_stats_path' "
            "or use a dataset whose meta/stats.json includes q01/q99 for observation.state and action."
        )

    preprocessor, _ = make_pre_post_processors(
        policy_cfg=cfg.value,
        pretrained_path=None,
        dataset_stats=dataset.meta.stats,
    )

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
    absolute_indices = np.asarray(raw_frames["index"], dtype=np.int64)
    episode_indices = np.asarray(raw_frames["episode_index"], dtype=np.int64).reshape(-1)
    frame_indices = np.asarray(raw_frames["frame_index"], dtype=np.int64).reshape(-1)
    frame_count = len(absolute_indices)
    if frame_count == 0:
        raise ValueError("Dataset has no frames.")

    value_model, dataloader = accelerator.prepare(value_model, dataloader)

    if accelerator.is_main_process:
        max_abs_index = int(np.max(absolute_indices))
        prediction_lookup = np.zeros(max_abs_index + 1, dtype=np.float32)
        prediction_seen = np.zeros(max_abs_index + 1, dtype=np.bool_)
        logging.info(
            "Start RISE value inference | world_size=%d batches=%d batch_size=%d (per device)",
            accelerator.num_processes,
            len(dataloader),
            cfg.batch_size,
        )
    else:
        prediction_lookup = None
        prediction_seen = None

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

            processed_batch = preprocessor(raw_batch)
            with accelerator.autocast():
                predicted_value = accelerator.unwrap_model(value_model).predict_value(processed_batch)

            gathered_idx = accelerator.gather_for_metrics(batch_indices)
            gathered_val = accelerator.gather_for_metrics(predicted_value)

            if accelerator.is_main_process:
                idx_np = tensor_to_numpy_f32(gathered_idx).astype(np.int64, copy=False).reshape(-1)
                val_np = tensor_to_numpy_f32(gathered_val).reshape(-1)
                prediction_lookup[idx_np] = val_np
                prediction_seen[idx_np] = True

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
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

        columns: dict[str, np.ndarray] = {
            cfg.value_field: predicted_values.astype(np.float32),
        }
        feature_infos: dict[str, dict[str, Any]] = {
            cfg.value_field: {"dtype": "float32", "shape": (1,), "names": None},
        }

        indicator_positive_ratio: float | None = None
        thresholds: dict[int, float] | None = None
        advantages: np.ndarray | None = None

        if cfg.compute_advantage:
            advantages = compute_rise_action_advantages_for_dataset(
                predicted_values,
                episode_indices,
                frame_indices,
                chunk_size=cfg.advantage_chunk_size,
                advantage_scaler=cfg.advantage_scaler,
            )
            logging.info(
                "RISE action_advantage stats | min=%.6f max=%.6f mean=%.6f std=%.6f",
                float(np.min(advantages)),
                float(np.max(advantages)),
                float(np.mean(advantages)),
                float(np.std(advantages)),
            )
            columns[cfg.advantage_field] = advantages.astype(np.float32)
            feature_infos[cfg.advantage_field] = {"dtype": "float32", "shape": (1,), "names": None}

        if cfg.compute_indicator:
            if advantages is None:
                raise RuntimeError("Indicator computation requires computed advantages.")

            if cfg.task_index_field not in raw_frames.column_names:
                raise KeyError(
                    f"Missing task feature '{cfg.task_index_field}' in dataset columns "
                    "while 'compute_indicator=true'."
                )
            task_indices = np.asarray(raw_frames[cfg.task_index_field], dtype=np.int64)

            if cfg.intervention_field in raw_frames.column_names:
                interventions = np.asarray(raw_frames[cfg.intervention_field], dtype=np.float32)
            else:
                interventions = np.zeros(frame_count, dtype=np.float32)

            thresholds = compute_task_thresholds(
                task_indices=task_indices,
                advantages=advantages,
                positive_ratio=cfg.positive_ratio,
            )
            indicators = binarize_advantages(
                task_indices=task_indices,
                advantages=advantages,
                thresholds=thresholds,
                interventions=interventions,
                force_intervention_positive=cfg.force_intervention_positive,
            )
            indicator_positive_ratio = float(np.mean(indicators.astype(np.float32)))
            logging.info(
                "Indicator stats | positive_ratio_target=%.4f positive_ratio_observed=%.4f",
                cfg.positive_ratio,
                indicator_positive_ratio,
            )

            columns[cfg.indicator_field] = indicators.astype(np.int64)
            feature_infos[cfg.indicator_field] = {"dtype": "int64", "shape": (1,), "names": None}

        write_columns_in_place(
            dataset_root=Path(dataset.root),
            absolute_indices=absolute_indices,
            columns=columns,
            feature_infos=feature_infos,
        )
        logging.info("Wrote RISE value annotations to dataset root: %s", dataset.root)

        for field, values in columns.items():
            if field in dataset.hf_dataset.column_names:
                dataset.hf_dataset = dataset.hf_dataset.remove_columns([field])
            dataset.hf_dataset = dataset.hf_dataset.add_column(field, values.tolist())

        result: dict[str, Any] = {
            "main_process": True,
            "world_size": int(accelerator.num_processes),
            "checkpoint": str(pretrained_dir),
            "num_frames": int(frame_count),
            "value_field": cfg.value_field,
            "advantage_field": cfg.advantage_field if cfg.compute_advantage else None,
            "indicator_field": cfg.indicator_field if cfg.compute_indicator else None,
            "indicator_positive_ratio": indicator_positive_ratio,
            "thresholds": thresholds,
            "output_dir": str(output_dir),
        }
    else:
        result = {
            "main_process": False,
            "world_size": int(accelerator.num_processes),
        }

    accelerator.wait_for_everyone()
    accelerator.end_training()
    return result


@parser.wrap()
def value_rise_infer(cfg: ValueRiseInferPipelineConfig) -> dict[str, Any]:
    return run_value_rise_infer_pipeline(cfg)


def main():
    register_third_party_plugins()
    value_rise_infer()


if __name__ == "__main__":
    main()
