#!/usr/bin/env bash
# Run from anywhere; uses accelerate for single- or multi-GPU inference.
# --runtime.batch_size is per GPU; effective global batch = batch_size * num_processes.
# Writes value / RISE v1 advantage / task-quantile indicator back to the dataset parquet files.
# Override prompt mode (default: use checkpoint config): --value.include_state_in_prompt=false
# Disable advantage or indicator with --compute-advantage=false or --compute-indicator=false.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

accelerate launch \
  --mixed_precision=bf16 \
  -m lerobot.scripts.lerobot_value_rise_infer \
  --inference.checkpoint_path=outputs/value_train/rise_value_example/checkpoints/020000/pretrained_model \
  --dataset.repo_id=socks6000 \
  --dataset.root=/mnt/data3/dataset/lerobot_socks_sft3000_auto1300_vr800/ \
  --runtime.batch_size=32 \
  --runtime.num_workers=4 \
  --seed=1000 \
  --compute-advantage=true \
  --compute-indicator=true \
  --positive_ratio=0.3 \
  --value_field=complementary_info.value_rise_ckpt20k \
  --advantage_field=complementary_info.advantage_rise_ckpt20k \
  --indicator_field=complementary_info.acp_indicator_rise_ckpt20k \
  --output_dir=outputs/value_rise_infer/rise_value_example/ckpt20k/
