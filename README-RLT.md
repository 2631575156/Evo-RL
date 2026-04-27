# Evo-RL RLT 复现运行说明

本文档说明新增的 RL Token（RLT）真机工作流。实现只新增 `rlt-collect`、`rlt-token-train`、`rlt-policy-train` 三个入口和 `lerobot.rlt` 模块，不修改原 ARX5 raw 数据格式、LeRobotDataset schema、数据处理脚本或 merge 脚本。

## 环境

推荐使用用户指定环境：

```bash
conda activate evo-data1-whs
pip install -e .
```

如果命令入口没有刷新，可直接使用模块形式：

```bash
python -m lerobot.scripts.rlt_token_train --help
python -m lerobot.scripts.rlt_policy_train --help
python -m lerobot.scripts.rlt_collect --help
```

## 入口说明

`rlt-token-train` 训练 3 层 encoder + 3 层 causal teacher-forcing decoder 的 RL token module。训练时冻结 base pi0.5 VLA，只保存 RL token checkpoint。

`rlt-policy-train` 从 merged LeRobotDataset 动态构造 RLT replay，不写回 dataset。critic 为 TD3-style twin Q，默认 update-to-data ratio 为 5，每 2 次 critic update 做 1 次 actor update；action chunk 默认 `C=10`，subsampling stride 默认 2。

`rlt-collect` 复用 ARX5 双臂真机 runtime、键盘控制、VR 接管和 raw recorder。`--mode rlt` 用 RLT stochastic actor 采集 online RL raw 数据；`--mode eval` 用 deterministic actor 做最终测试，默认不写训练 raw 目录。

## 从 Warm-up 开始

先使用仓库原有 ARX5 base VLA 命令采集 warm-up episodes：

```bash
lerobot-arx5-dual-infer \
  --task "你的任务描述" \
  --policy-path /path/to/pi05_or_sft_checkpoint \
  --raw-train-record-dir /path/to/raw/warmup \
  --duration 0.02
```

键盘流程沿用原仓库：`S` 开始 raw 录制，`R` 运行策略，`V` 进入 VR 接管，`D` 结束 episode，然后按 `0/1/2` 标注 failure/success/abandon。

将 raw 转为 LeRobotDataset：

```bash
process_arx5_raw_train_dataset \
  --raw-record-dir /path/to/raw/warmup \
  --output-root /path/to/lerobot/root \
  --repo-id warmup_dataset
```

合并 expert、warm-up、已有 online RL 数据：

```bash
lerobot-edit-dataset \
  --operation.type=merge \
  --operation.repo_ids expert_dataset warmup_dataset \
  --operation.output_repo_id merged_rlt_dataset \
  --operation.root /path/to/lerobot/root
```

## 训练 RL Token

```bash
rlt-token-train \
  --dataset.root /path/to/lerobot/root \
  --dataset.repo_id merged_rlt_dataset \
  --base-policy-path /path/to/pi05_or_sft_checkpoint \
  --output-dir outputs/rlt/token \
  --device cuda \
  --batch-size 8 \
  --train-steps 10000
```

多卡并行（DDP + torchrun）示例：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  -m lerobot.scripts.rlt_token_train \
  --dataset.root /path/to/lerobot/root \
  --dataset.repo_id merged_rlt_dataset \
  --base-policy-path /path/to/pi05_or_sft_checkpoint \
  --output-dir outputs/rlt/token \
  --device cuda \
  --batch-size 8 \
  --train-steps 10000
```

说明：

- `--batch-size` 是 **每个进程/每张卡** 的 batch size；全局 batch size = `batch-size * nproc_per_node`。
- DDP 模式会自动将每个进程绑定到 `cuda:LOCAL_RANK`，并使用 `DistributedSampler` 做数据切分。
- 仅 `rank=0` 进程负责保存 checkpoint、输出主日志与写 W&B，避免重复写入。
- `--device cuda` 即可；多卡场景下会自动解析到每卡对应设备，不需要手动传 `cuda:0/1/...`。

输出：

```text
outputs/rlt/token/checkpoints/last/rlt_token.pt
```

多任务 merged dataset 需要指定唯一任务：

```bash
--task-filter "你的任务描述"
```

## 训练 RLT Actor-Critic

```bash
rlt-policy-train \
  --dataset.root /path/to/lerobot/root \
  --dataset.repo_id merged_rlt_dataset \
  --base-policy-path /path/to/pi05_or_sft_checkpoint \
  --token-checkpoint outputs/rlt/token/checkpoints/last/rlt_token.pt \
  --output-dir outputs/rlt/policy \
  --device cuda \
  --chunk-length 10 \
  --stride 2 \
  --update-to-data-ratio 5 \
  --critic-updates-per-actor-update 2 \
  --ref-dropout-min 0.1 \
  --ref-dropout-max 0.5
```

输出：

```text
outputs/rlt/policy/checkpoints/last/rlt_policy.pt
```

同一个 `--output-dir` 再次运行会自动读取 `seen_replay_chunks`，只按新增 replay chunks 计算本轮更新数。

## Online RL 循环

采集一轮 online RL raw 数据：

```bash
rlt-collect --mode rlt \
  --task "你的任务描述" \
  --base-policy-path /path/to/pi05_or_sft_checkpoint \
  --token-checkpoint outputs/rlt/token/checkpoints/last/rlt_token.pt \
  --policy-checkpoint outputs/rlt/policy/checkpoints/last/rlt_policy.pt \
  --raw-train-record-dir /path/to/raw/online_round_001 \
  --duration 0.02
```

然后复用原脚本处理与合并：

```bash
process_arx5_raw_train_dataset \
  --raw-record-dir /path/to/raw/online_round_001 \
  --output-root /path/to/lerobot/root \
  --repo-id online_round_001

lerobot-edit-dataset \
  --operation.type=merge \
  --operation.repo_ids merged_rlt_dataset online_round_001 \
  --operation.output_repo_id merged_rlt_dataset_next \
  --operation.root /path/to/lerobot/root

rlt-policy-train \
  --dataset.root /path/to/lerobot/root \
  --dataset.repo_id merged_rlt_dataset_next \
  --base-policy-path /path/to/pi05_or_sft_checkpoint \
  --token-checkpoint outputs/rlt/token/checkpoints/last/rlt_token.pt \
  --output-dir outputs/rlt/policy \
  --device cuda
```

循环次数由人工决定；本实现不做异步训练和自动 loop。

## 最终测试

```bash
rlt-collect --mode eval \
  --task "你的任务描述" \
  --base-policy-path /path/to/pi05_or_sft_checkpoint \
  --token-checkpoint outputs/rlt/token/checkpoints/last/rlt_token.pt \
  --policy-checkpoint outputs/rlt/policy/checkpoints/last/rlt_policy.pt \
  --eval-record-dir outputs/rlt/eval_records \
  --duration 0.02
```

`eval` 模式 actor 使用 deterministic mean，不默认写 `--raw-train-record-dir`，避免误并入训练集。

## 重要约定

RLT 训练只使用 proprioceptive position，即 `observation.state`，暂不使用 velocity。

人类接管 step 的 VLA reference 会在 replay 动态构造时被真实执行动作覆盖，不需要改 dataset schema。

reference action dropout 生效时，该样本 `beta_eff=0`，不会计算 BC regularizer；`--ref-dropout-min` 和 `--ref-dropout-max` 相同即可固定 dropout 比例。

如果本地 dataset 缺少 stats，代码会退化为近似不归一化并在注释中标出 `# TODO: Need checking!`，正式实验前应确保 merged dataset 的 `meta/stats.json` 完整。

