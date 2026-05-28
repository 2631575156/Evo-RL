#!/usr/bin/env bash
set -euo pipefail

# Example RISE value training launch script.
# 1) Compute norm stats first:
#    python -m lerobot.values.rise.scripts.compute_rise_norm_stats \
#      --dataset.repo_id=<repo> --dataset.root=<root> \
#      --output_dir=assets/<asset_id>
# 2) Point --value.norm_stats_path and --value.pretrained_path at π0.5 ckpt.
# Loss masks (defaults): progress on expert, TD on expert+autonomous.
# Do NOT filter dataset to expert-only; use trajectory_types='[expert,autonomous]' or None.

accelerate launch \
  --mixed_precision=bf16 \
  -m lerobot.scripts.lerobot_value_rise_train \
  --value.type=rise \
  --value.norm_stats_path=assets/<asset_id> \
  --value.pretrained_path=<path/to/pi05_checkpoint> \
  --value.progress_trajectory_types='[expert]' \
  --value.td_trajectory_types='[expert,autonomous]' \
  --value.action_horizon=50 \
  --value.action_dim=32 \
  --value.n_future=1 \
  --value.value_TD_learning=true \
  --value.apply_blur_visual_aug=true \
  --value.optimizer_lr=2.5e-5 \
  --value.scheduler_warmup_steps=1000 \
  --value.scheduler_decay_steps=100000 \
  --value.scheduler_decay_lr=2.5e-6 \
  --targets.success_field=episode_success \
  --targets.default_success=failure \
  --batch_size=16 \
  --steps=50000 \
  --save_freq=5000 \
  --save_checkpoint=true \
  --wandb.enable=true  \
  --wandb.disable_artifact=true  \
  --job_name=rise_value_example \
  --dataset.repo_id=<repo_id> \
  --dataset.root=<dataset_root> \
  --dataset.trajectory_types='[expert,autonomous]' \
  --output_dir=outputs/value_train/rise_value_example
