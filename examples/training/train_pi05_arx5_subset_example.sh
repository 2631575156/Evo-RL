#!/usr/bin/env bash
# Example: pi05 finetune on local ARX5 subset with default LeRobot training (no ACP / no RA-BC).
#
# Prerequisites:
#   1) Dataset in LeRobot v3.0 layout under DATASET_ROOT (convert if still v2.1):
#        python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 \
#          --repo-id=arx5_subset \
#          --root=/mnt/data/dataset/lerobot/ARX5 \
#          --push-to-hub=false
#   2) Rename flat columns + optional OpenPI stats:
#        python examples/training/prepare_arx5_lerobot_for_pi05.py \
#          --dataset-root="${DATASET_ROOT}" \
#          --openpi-norm-stats=/mnt/data/lhm/openpi/assets/pi0_arx5_finetune/lerobot/arx5_subset/norm_stats.json
#   3) pip install -e ".[pi]" in this repo; conda env per AGENTS.md
#
# Multi-GPU: set NUM_GPUS, or leave unset to auto-detect.
# Auto-detect uses torch.cuda.device_count() so it matches PyTorch's view of GPUs and
# respects CUDA_VISIBLE_DEVICES. (nvidia-smi -L counts all physical GPUs and can
# overshoot → "invalid device ordinal" on ranks that have no GPU.)
# Effective batch size = batch_size × NUM_GPUS (each rank uses one batch_size).

set -euo pipefail

DATASET_ROOT="${DATASET_ROOT:-/mnt/data/dataset/lerobot/ARX5/arx5_subset}"
OUT="${OUT:-./outputs/train/pi05_arx5_subset}"
PRETRAINED_PATH="${PRETRAINED_PATH:-lerobot/pi05_base}"
if [[ -z "${NUM_GPUS:-}" ]]; then
  NUM_GPUS="$(
    python3 -c 'import torch; n=torch.cuda.device_count(); print(n if n>0 else 1)' 2>/dev/null || echo 1
  )"
  if [[ "${NUM_GPUS}" -lt 1 ]]; then
    NUM_GPUS=1
  fi
fi

# use_imagenet_stats=false: skip injecting ImageNet mean/std into dataset.meta.stats per camera key.
# Safe for pi05 (visual normalization is IDENTITY); avoids KeyError when stats.json lacks camera entries.
ARGS=(
  --dataset.repo_id=arx5_subset
  --dataset.root="${DATASET_ROOT}"
  --dataset.use_imagenet_stats=false
  --policy.type=pi05
  --policy.pretrained_path=lerobot/pi05_base
  --policy.empty_cameras=1
  --output_dir="${OUT}"
  --job_name=pi05_arx5_subset
  --steps=20000
  --batch_size=32
  --policy.dtype=bfloat16
  --policy.gradient_checkpointing=true
  --policy.device=cuda
  --policy.push_to_hub=false
  --wandb.enable=true
  --wandb.disable_artifact=true
)

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  accelerate launch \
    --multi_gpu \
    --num_processes="${NUM_GPUS}" \
    --mixed_precision=bf16 \
    -m lerobot.scripts.lerobot_train \
    "${ARGS[@]}"
else
  lerobot-train "${ARGS[@]}"
fi
