#!/usr/bin/env bash
# Run from anywhere; uses accelerate for single- or multi-GPU inference.
# --runtime.batch_size is per GPU; effective global batch = batch_size * num_processes.
# --viz.num=N: sample up to N episodes per trajectory type (expert, autonomous, intervention),
#   from dataset-filtered available episodes (max 3N videos). Use
#   --viz.stratified-by-trajectory-type=false for legacy global sampling of N total.
# Override prompt mode (default: use checkpoint config): --value.include_state_in_prompt=false
# RISE v1 action_advantage is computed from predicted values (default chunk_size=50) and drawn
# as an orange curve in overlay videos. Disable with --compute-advantage=false or
# --viz.show-advantage=false. For heavy exports on multi-GPU, prefer single-GPU viz or smaller --viz.num.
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
  --viz.enable=true \
  --viz.num=10 \
  --seed=1000 \
  --viz.video_keys=observation.images.base \
  --viz.show-advantage=true \
  --compute-advantage=true \
  --output_dir=outputs/value_viz/rise_value_example/ckpt20k/
