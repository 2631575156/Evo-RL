#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

: "${RLT_TASK_NAME:=arx5_towel_rlt_v1}"
: "${RLT_REPO_ID:=local/${RLT_TASK_NAME}}"
: "${RLT_RAW_ROOT:=/mnt/data/dataset/raw/${RLT_TASK_NAME}}"
: "${RLT_LEROBOT_ROOT:=/mnt/data/dataset/lerobot/${RLT_TASK_NAME}}"
: "${RLT_BUFFER_ROOT:=/mnt/data/dataset/rlt_buffer/${RLT_TASK_NAME}}"
: "${RLT_OUTPUT_ROOT:=${PWD}/outputs/rlt/${RLT_TASK_NAME}}"
: "${RLT_VLA_PATH:=lerobot/pi05_base}"
: "${RLT_TASK:=Fold the towel and put it on the edge of the table}"

echo "[RLT] process expert dataset"
rlt-process-dataset \
  --raw-record-dir "${RLT_RAW_ROOT}/expert" \
  --output-root "${RLT_LEROBOT_ROOT}/expert" \
  --repo-id "${RLT_REPO_ID}_expert" \
  --overwrite

echo "[RLT] train token module"
rlt-token-train \
  --dataset.repo_id "${RLT_REPO_ID}_expert" \
  --dataset.root "${RLT_LEROBOT_ROOT}/expert" \
  --policy.pretrained_path "${RLT_VLA_PATH}" \
  --steps 20000 \
  --output-dir "${RLT_OUTPUT_ROOT}/token"

echo "[RLT] safe warmup replay"
rlt-warmup-collect \
  --task "${RLT_TASK}" \
  --policy-path "${RLT_VLA_PATH}" \
  --token-path "${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt" \
  --record-dir "${RLT_RAW_ROOT}/warmup" \
  --replay-root "${RLT_BUFFER_ROOT}" \
  --safe-mode

echo "[RLT] train online learner from replay"
rlt-online-train \
  --task "${RLT_TASK}" \
  --policy-path "${RLT_VLA_PATH}" \
  --token-path "${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt" \
  --replay-root "${RLT_BUFFER_ROOT}" \
  --record-dir "${RLT_RAW_ROOT}/online" \
  --output-dir "${RLT_OUTPUT_ROOT}/online" \
  --safe-mode

echo "[RLT] done"
