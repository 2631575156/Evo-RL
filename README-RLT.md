# Evo-RL RLT 复现使用说明

本文档说明本仓库新增的 RL Token（RLT）实现。新增代码位于 `src/lerobot/policies/rlt/` 与 `src/lerobot/scripts/rlt_*.py`，所有命令均以 `rlt-` 为前缀，不改写原有 `lerobot-*` 命令行为。

## 环境准备

```bash
cd /mnt/data/whs/Evo-RL
conda activate evo-rl-whs
export PYTHONPATH=$PWD/src:$PYTHONPATH

export RLT_TASK_NAME=arx5_towel_rlt_v1
export RLT_REPO_ID=local/${RLT_TASK_NAME}
export RLT_RAW_ROOT=/mnt/data/dataset/raw/${RLT_TASK_NAME}
export RLT_LEROBOT_ROOT=/mnt/data/dataset/lerobot/${RLT_TASK_NAME}
export RLT_BUFFER_ROOT=/mnt/data/dataset/rlt_buffer/${RLT_TASK_NAME}
export RLT_OUTPUT_ROOT=$PWD/outputs/rlt/${RLT_TASK_NAME}
export RLT_VLA_PATH=lerobot/pi05_base
```

## 运行顺序

1. 采集专家 raw 数据：

```bash
rlt-record \
  --mode expert \
  --task "Fold the towel and put it on the edge of the table" \
  --policy-path ${RLT_VLA_PATH} \
  --record-dir ${RLT_RAW_ROOT}/expert \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --control-hz 50 \
  --vla-horizon 50 \
  --execution-horizon 10 \
  --safe-mode
```

当前真实 ARX5 采集接线处保留为显式 `NotImplementedError`，请先使用 `--safe-mode` 或复用现有 `lerobot-arx5-infer --raw-train-record-dir` 采集 raw 数据。

2. raw 转 LeRobot：

```bash
rlt-process-dataset \
  --raw-record-dir ${RLT_RAW_ROOT}/expert \
  --output-root ${RLT_LEROBOT_ROOT}/expert \
  --repo-id ${RLT_REPO_ID}_expert \
  --action-dim 14 \
  --state-dim 14 \
  --overwrite
```

3. 训练 RL Token：

```bash
rlt-token-train \
  --dataset.repo_id ${RLT_REPO_ID}_expert \
  --dataset.root ${RLT_LEROBOT_ROOT}/expert \
  --policy.type pi05 \
  --policy.pretrained_path ${RLT_VLA_PATH} \
  --token.rl-token-dim 2048 \
  --token.encoder-hidden-dim 4096 \
  --token.decoder-layers 3 \
  --token.decoder-heads 8 \
  --token.decoder-ffn-hidden-dim 4096 \
  --token.max-reconstruct-tokens 256 \
  --batch-size 16 \
  --steps 20000 \
  --lr 1e-4 \
  --weight-decay 1e-4 \
  --grad-clip-norm 1.0 \
  --save-freq 2000 \
  --output-dir ${RLT_OUTPUT_ROOT}/token
```

4. Warmup replay：

```bash
rlt-warmup-collect \
  --task "Fold the towel and put it on the edge of the table" \
  --policy-path ${RLT_VLA_PATH} \
  --token-path ${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt \
  --record-dir ${RLT_RAW_ROOT}/warmup \
  --replay-root ${RLT_BUFFER_ROOT} \
  --warmup-steps 1000 \
  --stride 2 \
  --control-hz 50 \
  --vla-horizon 50 \
  --chunk-length 10 \
  --safe-mode
```

5. Online TD3 训练：

```bash
rlt-online-train \
  --task "Fold the towel and put it on the edge of the table" \
  --policy-path ${RLT_VLA_PATH} \
  --token-path ${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt \
  --replay-root ${RLT_BUFFER_ROOT} \
  --record-dir ${RLT_RAW_ROOT}/online \
  --output-dir ${RLT_OUTPUT_ROOT}/online \
  --chunk-length 10 \
  --stride 2 \
  --gamma 0.999 \
  --batch-size 256 \
  --min-replay-size 256 \
  --update-to-data-ratio 5 \
  --critic-updates-per-actor-update 2 \
  --actor-hidden-dims 1024 1024 1024 \
  --critic-hidden-dims 1024 1024 1024 \
  --actor-std 0.05 \
  --actor-lr 3e-4 \
  --critic-lr 3e-4 \
  --target-tau 0.005 \
  --target-noise-std 0.02 \
  --target-noise-clip 0.05 \
  --beta 0.05 \
  --reference-dropout-min 0.05 \
  --reference-dropout-max 0.50 \
  --reference-dropout-schedule-steps 20000 \
  --safe-mode
```

6. 评估与导出：

```bash
rlt-eval \
  --task "Fold the towel and put it on the edge of the table" \
  --policy-path ${RLT_VLA_PATH} \
  --token-path ${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt \
  --actor-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/actor.pt \
  --stats-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/stats.json \
  --episodes 50 \
  --record-dir ${RLT_RAW_ROOT}/eval \
  --safe-mode

rlt-export \
  --policy-path ${RLT_VLA_PATH} \
  --token-path ${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt \
  --actor-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/actor.pt \
  --config-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/rlt_config.json \
  --stats-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/stats.json \
  --output-dir ${RLT_OUTPUT_ROOT}/exported_rlt_policy
```

## 快速 smoke test

```bash
python -m compileall src/lerobot/policies/rlt src/lerobot/scripts/rlt_*.py
pytest tests/rlt
rlt-token-train --dry-run --steps 2 --batch-size 2 --token.vla-embedding-dim 32 --token.rl-token-dim 32 --token.encoder-hidden-dim 64 --token.decoder-layers 1 --token.decoder-heads 4 --token.decoder-ffn-hidden-dim 64 --output-dir /tmp/rlt-token-smoke
rlt-warmup-collect --replay-root /tmp/rlt-buffer-smoke --warmup-steps 300 --rl-token-dim 32 --safe-mode
rlt-online-train --replay-root /tmp/rlt-buffer-smoke --output-dir /tmp/rlt-online-smoke --rl-token-dim 32 --batch-size 8 --min-replay-size 8 --num-update-groups 2 --safe-mode
```

## 实现说明

- `RLTTokenModule` 使用 deterministic uniform subsampling、MLP encoder 与 causal decoder teacher forcing。
- `RLTActor` 输出 normalized action chunk，`RLTTwinCritic` 与 `RLTTD3Trainer` 实现文档要求的 TD3 target、reference dropout、2:1 critic/actor update。
- `RLTReplayBuffer` 独立保存 `transitions.npz`、`meta.json` 与 `index.jsonl`，不改变 LeRobot dataset schema。
- 真机 warmup/online/eval 的电机执行路径需要继续接入 ARX5 runtime；代码中已用中文注释和 `# TODO: Need checking!` 标出不确定实现点。
