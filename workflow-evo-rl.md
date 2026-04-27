# 数采 + 训练流程

## 1. 数据采集

### 1.1 专家数据

```python
# 构造数据集，左右臂
ARX_X5_DUAL_STATE_NAMES = (
    [f"right_joint_{i}.pos" for i in range(1, 8)]
    + [f"left_joint_{i}.pos" for i in range(1, 8)]
)
```

### 1.2 `stats.json`

```text
# stats.json 如何计算
# 统计内容包含：min/max/mean/std/count 以及分位数 q01/q10/q50/q90/q99
```

> 注意：以下步骤都需要根据实际情况修改参数和目录。

### 1.3 专家数据转 LeRobot

```bash
bash scripts/hardware/record_data/convert_raw2lerobot.sh
```

### 1.4 RL 数据转 LeRobot

```bash
python -m lerobot.scripts.process_arx5_raw_train_dataset \
    --raw-record-dir xxx \
    --merged-dir xxx_merge \
    --output-root xxx_lerobot \
    --repo-id xxxx \
    --overwrite
```

### 1.5 合并数据集

```bash
ln -s /home/user/workspace/zsj/datasets/arx5/towel_expert_lerobot \
    ~/.cache/huggingface/lerobot/towel_expert_lerobot

ln -s /home/user/workspace/zsj/datasets/arx5/towel_rl_0414 \
    ~/.cache/huggingface/lerobot/towel_rl_0414

ln -s /home/user/workspace/zsj/datasets/arx5/towel_rl_1_0414 \
    ~/.cache/huggingface/lerobot/towel_rl_1_0414

lerobot-edit-dataset \
    --repo_id=towel_all_merged \
    --operation.type=merge \
    --operation.repo_ids="['towel_expert_lerobot','towel_rl_0414','towel_rl_1_0414']"
```

## 2. SFT

### 2.1 常规 SFT 训练

原文备注：使用 `vol_cluster_3`。

```bash
cd /mnt/data0/lhm/Evo-RL && conda activate evo-rl
export CUDA_VISIBLE_DEVICES=4,5,6,7

accelerate launch \
    --mixed_precision=bf16 \
    -m lerobot.scripts.lerobot_train \
    --dataset.use_imagenet_stats=false \
    --policy.type=pi05 \
    --policy.pretrained_path=lerobot/pi05_base \
    --steps=20000 \
    --batch_size=32 \
    --policy.dtype=bfloat16 \
    --policy.gradient_checkpointing=true \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --wandb.enable=true \
    --wandb.disable_artifact=true \
    --save_freq=5000 \
    --job_name=pi05_arx5_train \
    --dataset.repo_id=noetix/arx5_subset \
    --dataset.root=/mnt/data/dataset/noetix/arx5_subset \
    --output_dir=./outputs/demo_0401
```

原文备注：最后三行需要修改；如果是两路摄像头，还需要加：

```bash
--policy.empty_cameras=1
```

### 2.2 Resume 命令

原文备注：需要去掉 `pretrained_path`，再加上 resume 相关参数。

```bash
accelerate launch \
    --mixed_precision=bf16 \
    -m lerobot.scripts.lerobot_train \
    --dataset.use_imagenet_stats=false \
    --steps=20000 \
    --batch_size=32 \
    --policy.dtype=bfloat16 \
    --policy.gradient_checkpointing=true \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --wandb.enable=true \
    --wandb.disable_artifact=true \
    --save_freq=5000 \
    --job_name=pi05_arx5_train \
    --dataset.repo_id=noetix/arx5_subset \
    --dataset.root=/mnt/data/dataset/noetix/arx5_subset \
    --output_dir=./outputs/aaaaaa \
    --resume=true \
    -- \
    config_path=./outputs/aaaaaaa/checkpoints/last/pretrained_model/train_config.json
```

## 3. 真机推理

### 3.1 单臂推理

```bash
python src/lerobot/scripts/lerobot_arx5_infer.py \
    --execution-horizon 25 \
    --task "Put the slippers on the shelf" \
    --policy-path checkpoints/pi05_slipper_test0/ \
    --cameras front:335122271555 wrist:409122272986 \
    --record-dir /home/user/workspace/whs/Evo-RL/inference_records \
    --safe-mode
```

### 3.2 双臂推理

```bash
python -m lerobot.scripts.lerobot_arx5_dual_infer \
    --task "Fold the towel and put it on the edge of the table" \
    --policy-path checkpoints/dual_towel/pretrained_model/ \
    --left-can-port can0 \
    --right-can-port can1 \
    --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986
```

## 4. Value train

### 4.1 常规 Value 训练

原文备注：使用 `vol_cluster`。

```bash
cd /mnt/data/whs/Evo-RL-lite && conda activate evo-rl

CUDA_VISIBLE_DEVICES=4 accelerate launch \
    --mixed_precision=bf16 \
    -m lerobot.scripts.lerobot_value_train \
    --value.type=pistar06 \
    --value.dtype=bfloat16 \
    --value.push_to_hub=false \
    --batch_size=16 \
    --steps=10000 \
    --save_freq=2000 \
    --save_checkpoint=true \
    --wandb.enable=true \
    --wandb.disable_artifact=true \
    --job_name=arx_slipper_v1 \
    --dataset.repo_id=noetix/arx5_subset \
    --dataset.root=/mnt/data/dataset/noetix/arx5_subset \
    --output_dir=outputs/value_train/arx_cups
```

### 4.2 特殊 finetune 脚本

原文备注：这是一个特殊 finetune 脚本，可以忽略。

```bash
bash scripts/run_value_tuning.sh \
    --train-dataset-root /root/.cache/huggingface/lerobot/towel_all_merged \
    --train-dataset-repo-id towel_all_merged \
    --infer-dataset-root /mnt/data/dataset/lerobot/lerobot_towel_rl_0416_0_new \
    --infer-dataset-repo-id local/lerobot_towel_rl_0416_0 \
    --value-gpus 0 \
    --infer-gpus 0 \
    --value-batch-size 32 \
    --viz-video-key observation.images.base \
    --viz-episodes all \
    --value-save-freq 12000 \
    --value-steps 24000 \
    --infer-batch-size 64 \
    --c-fail-coef 0.995 \
    --freeze-language-model true \
    --freeze-vision-encoder true \
    --length-scale-quantile 0.9 \
    --run-tag qua_0.9_freeze_true_coef_0.995
```

原文备注：

- 最后一行把这轮的参数写成 tag，实验多了好区分。
- 这组参数正在测试，可以直接测试别的参数。
- 下面两个参数决定在哪个 GPU 上运行：

```bash
--value-gpus 0 \
--infer-gpus 0 \
```

调参：RL value 调参。

## 5. 真机测试

原文此处仅保留标题，未提供具体命令或说明。

## 6. 干预数据采集

原文此处仅保留标题，未提供具体命令或说明。

## 7. RL 训练

原文说明：同时包括 `value train`、`value infer`、`policy train`。

### 7.1 常规 RL 训练流程

```bash
cd /mnt/data/lhm/Evo-RL
conda activate evo-rl

bash scripts/run_acp_pipeline.sh --skip-backup \
    --dataset-root /root/.cache/huggingface/lerobot/towel_all_merged \
    --dataset-repo-id towel_all_merged \
    --policy-steps 20000 \
    --policy-save-freq 5000 \
    --policy-pretrained-path /mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model/ \
    --value-gpus 0 \
    --infer-gpus 0 \
    --policy-gpus 0,1,2,3,4,5,6,7 \
    --acp-negative-bottom-ratio 0.3 \
    --acp-positive-top-duplicate-ratio 0.3
```

### 7.2 RL 训练中断后的 Resume 流程

```bash
bash scripts/run_acp_pipeline.sh \
    --skip-backup \
    --skip-value-train \
    --run-tag acp_20260422_151220 \
    --field-tag acp_20260422_151220 \
    --value-checkpoint-path outputs/pipeline/acp_20260422_151220/value_train \
    --value-checkpoint-ref last \
    --dataset-root /root/.cache/huggingface/lerobot/towel_all_merged \
    --dataset-repo-id towel_all_merged \
    --value-batch-size 32 \
    --value-steps 24000 \
    --value-save-freq 12000 \
    --infer-batch-size 64 \
    --policy-batch-size 64 \
    --policy-steps 20000 \
    --policy-save-freq 5000 \
    --policy-pretrained-path /mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model/ \
    --value-gpus 0 \
    --infer-gpus 0 \
    --policy-gpus 0,1,2,3,4,5,6,7 \
    --acp-negative-bottom-ratio 0.3 \
    --acp-positive-top-duplicate-ratio 0.3 \
    --c_fail_coef 0.995 \
    --length-scale-quantile 0.9
```
