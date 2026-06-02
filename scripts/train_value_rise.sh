#!/usr/bin/env bash
set -euo pipefail

# Example RISE value training launch script.
# Normalization stats (choose one):
# 1) Use dataset meta/stats.json directly when it already contains q01/q99 for
#    observation.state and action (omit --value.norm_stats_path).
# 2) Or precompute RISE-specific stats first:
#    python -m lerobot.values.rise.scripts.compute_rise_norm_stats \
#      --dataset.repo_id=<repo> --dataset.root=<root> \
#      --output_dir=assets/<asset_id>
#    then pass --value.norm_stats_path=assets/<asset_id>
# Point --value.pretrained_path at π0.5 ckpt (e.g. lerobot/pi05_base; auto-downloads from HF).
# Loss masks (defaults): progress on expert, TD on expert+autonomous.
# Do NOT filter dataset to expert-only; use trajectory_types='[expert,autonomous]' or None.
# Optional TD curriculum: progress-only for first K steps, then TD+progress:
#   --value.td_start_step=10000
# Task-only prompt (no joint state in language): --value.include_state_in_prompt=false
# Optional encoder freeze (defaults: both trainable):
#   --value.freeze_vision_encoder=true
#   --value.freeze_language_model=true
# Equivalent to freezing both encoders: --value.freeze_vlm_backbone=true
#
# After training, visualize predicted values (overlay videos under output_dir/viz/):
#   ./scripts/vis_value_rise.sh \
#     --inference.checkpoint_path=outputs/value_train/rise_value_example \
#     --inference.checkpoint_ref=last \
#     --dataset.repo_id=socks6000 \
#     --dataset.root=/mnt/data3/dataset/lerobot_socks_sft3000_auto1300_vr800/ \
#     --viz.episodes=all

accelerate launch \
  --mixed_precision=bf16 \
  -m lerobot.scripts.lerobot_value_rise_train \
  --value.type=rise \
  --value.pretrained_path=lerobot/pi05_base \
  --value.optimizer_lr=2.5e-5 \
  --value.scheduler_warmup_steps=2000 \
  --value.scheduler_decay_steps=50000 \
  --value.scheduler_decay_lr=2.5e-6 \
  --value.freeze_vision_encoder=true \
  --batch_size=16 \
  --steps=50000 \
  --save_freq=2500 \
  --save_checkpoint=true \
  --wandb.enable=true  \
  --wandb.disable_artifact=true  \
  --job_name=value_rise_model_freeze_vision_cluster4 \
  --dataset.repo_id=socks6000 \
  --dataset.root=/mnt/data3/dataset/lerobot_socks_sft3000_auto1300_vr800/ \
  --dataset.trajectory_types='[expert,autonomous]' \
  --output_dir=outputs/value_train/rise_value_freeze_vision
