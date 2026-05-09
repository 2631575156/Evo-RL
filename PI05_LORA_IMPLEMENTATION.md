# pi05 LoRA Implementation Notes

本文档总结当前 `feature/pi05-lora-finetune` 分支中的 pi05 LoRA SFT 实现。

## 总体策略

当前 LoRA 默认采用 “action expert + 动作投影层” 策略：

- 冻结 pi05 大部分预训练底座参数。
- 对 action expert 的 attention `q_proj` / `v_proj` 注入 LoRA adapter。
- 对动作相关 projection 层使用 `modules_to_save` 完整训练并保存。

这种方式比全量微调显存和通信量更低，同时仍然让动作专家可以适配新任务动作分布。

## PEFT 配置

默认 PEFT 配置位于 `src/lerobot/policies/pi05/modeling_pi05.py`。

LoRA target：

```text
.*\.gemma_expert\..*\.self_attn\.(q|v)_proj
```

含义：

- 只匹配 `model.paligemma_with_expert.gemma_expert` 内部层。
- 只对 self-attention 的 `q_proj` 和 `v_proj` 加 LoRA。
- 不对视觉编码器、PaliGemma language backbone、MLP、k_proj、o_proj 做默认 LoRA。

完整训练并保存的模块：

```text
action_in_proj
action_out_proj
time_mlp_in
time_mlp_out
```

这些层是 pi05 动作空间和 expert hidden space 之间的小 projection：

- `action_in_proj`：把 noisy action / action token 投影到 expert hidden space。
- `action_out_proj`：把 expert 输出投影回 action 维度。
- `time_mlp_in` / `time_mlp_out`：处理 flow matching 时间步嵌入。

它们参数量小，但直接影响机器人动作输出，所以不做低秩分解，而是完整训练。

## LoRA 参数

`PeftConfig` 现在支持：

```text
peft.method_type=LORA
peft.r=16
peft.lora_alpha=32
peft.lora_dropout=0.05
peft.bias=none
```

LoRA 的有效权重形式是：

```text
W_eff = W + scale * B @ A
scale = lora_alpha / r
```

其中原始权重 `W` 冻结，只训练低秩矩阵 `A/B`。

## 启动方式

启动脚本通过环境变量打开 LoRA：

```bash
ENABLE_LORA=true
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.05
LORA_BIAS=none
```

脚本会自动追加：

```bash
--peft.method_type=LORA
--peft.r=$LORA_R
--peft.lora_alpha=$LORA_ALPHA
--peft.lora_dropout=$LORA_DROPOUT
--peft.bias=$LORA_BIAS
```

## Train/Test Loss

SFT 现在默认按 episode 做 `95/5` train/test split：

```bash
TEST_SPLIT_RATIO=0.05
TEST_LOSS_BATCHES=8
TEST_LOSS_FREQ=
```

行为：

- train dataloader 只采样 train episodes。
- test dataloader 只采样 test episodes。
- test loss 只做 forward，不做 backward，不更新 optimizer。
- `TEST_LOSS_FREQ` 为空时跟随 `LOG_FREQ`。
- dataset 仍然只读，不会向 parquet 写入任何字段。

WandB 曲线：

```text
train/loss
eval/test_loss
eval/test_loss_batches
eval/test_num_frames
eval/test_num_episodes
```

## Checkpoint 内容

LoRA checkpoint 中包含：

```text
adapter_config.json
adapter_model.safetensors
config.json
train_config.json
policy_preprocessor.json
policy_postprocessor.json
training_state/*
```

其中：

- `adapter_model.safetensors` 保存 LoRA adapter 和 `modules_to_save` 中的 projection 层。
- `adapter_config.json` 保存 LoRA target、rank、alpha、dropout 等配置。
- `train_config.json` 保存训练参数，包括 LoRA 和 train/test split 配置。

## cluster_0 towel 训练命令

在 h20-1 开发并同步代码后，可用 cluster_0 单机 8 卡启动：

```bash
cd /mnt/data1/ljh/Evo-RL-git

RUN_ID=pi05_lora_cluster0_towel_train \
NODE_HOSTS_CSV=cluster_0 \
MAIN_PROCESS_IP=10.0.0.203 \
NUM_MACHINES=1 \
NUM_PROCESSES=8 \
CONDA_ENV_NAME=evo-rl_ljh \
ENABLE_LORA=true \
WANDB_ENABLE=true \
WANDB_MODE=online \
TRAIN_STEPS=20000 \
BATCH_SIZE=32 \
LOG_FREQ=50 \
SAVE_FREQ=2000 \
TEST_SPLIT_RATIO=0.05 \
TEST_LOSS_BATCHES=8 \
SYNC_PROJECT=0 \
SYNC_DATASET=0 \
DATASET_ROOT=/mnt/data1/ljh/dataset/lerobot_towel_mid300_left_right_50 \
DATASET_REPO_ID=local/towel_mid300_left_right_50 \
POLICY_REPO_ID=local/pi05_towel_mid300_left_right_50_lora \
bash run_h20_a800_4node.sh
```
