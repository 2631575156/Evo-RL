#!/usr/bin/env bash
# Run from anywhere; uses accelerate for single- or multi-GPU inference.
# --runtime.batch_size is per GPU; effective global batch = batch_size * num_processes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

accelerate launch \
  --mixed_precision=bf16 \
  -m lerobot.scripts.lerobot_value_rise_viz \
  --inference.checkpoint_path=outputs/value_train/rise_value_example/checkpoints/020000/pretrained_model \
  --dataset.repo_id=socks6000 \
  --dataset.root=/mnt/data3/dataset/lerobot_socks_sft3000_auto1300_vr800/ \
  --viz.num=30 \
  --seed=1000 \
  --viz.video_keys=observation.images.base \
  --output_dir=outputs/value_viz/rise_value_example/ckpt20k/
