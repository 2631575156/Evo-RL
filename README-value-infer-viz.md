# Value Indicator 可视化

目标：用指定 checkpoint 对指定 episode 做 value / indicator 可视化。

## Viz 只读模式（推荐）

当 `--viz.enable=true` 时，默认 **不写回** `--dataset.root` 下的 parquet / `meta/info.json`：

- 推理结果仅保留在内存中，用于生成 overlay 视频
- 可直接对**原始数据集**运行，无需复制副本
- 未指定 `--dataset.episodes` 时，会自动只对 `--viz.episodes` 指定的 episode 做推理

```bash
cd /path/to/Evo-RL

ORIG=/path/to/original_dataset
OUT=/path/to/output_dir

CUDA_VISIBLE_DEVICES=0 lerobot-value-infer \
  --dataset.repo_id=local/my_dataset \
  --dataset.root="$ORIG" \
  --dataset.download_videos=false \
  --inference.checkpoint_path=/path/to/checkpoints/012000/pretrained_model \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.value_field=complementary_info.value_ckpt012000 \
  --acp.advantage_field=complementary_info.advantage_ckpt012000 \
  --acp.indicator_field=complementary_info.acp_indicator_ckpt012000 \
  --viz.enable=true \
  --viz.episodes=0,5,12 \
  --viz.video_key=observation.images.base \
  --viz.overwrite=true \
  --output_dir="$OUT" \
  --job_name=value_viz_ckpt012000
```

说明：`acp.*_field` 名称在此模式下仅作为内存列名，**不会**写入 parquet。

### 可视化 overlay 内容

默认（仅 `--viz.enable=true`）在相机画面上叠加 **value 曲线**。

可选开关：

```bash
--viz.advantages    # 额外绘制 advantage 曲线，并在其 band 内显示 y=0 零线
--viz.indicator     # 额外绘制 ACP indicator 曲线
```

示例：

```bash
  --viz.enable=true \
  --viz.episodes=0,5,12 \
  --viz.advantages \
  --viz.indicator \
```

输出位置：

```bash
$OUT/value/viz/
```

## 推理 + 写回 + 可视化

若 pipeline 需要同时将 value / advantage / indicator 写回数据集，显式开启：

```bash
--viz.enable=true \
--inference.write_to_dataset=true
```

此模式下仍建议对数据集副本操作，避免污染原始数据。

## 多相机版本

```bash
--viz.video_keys=observation.images.base,observation.images.left_wrist,observation.images.right_wrist
```

## 只重新导出视频

若数据集中已有 value / advantage / indicator 字段，可跳过 checkpoint 推理：

```bash
CUDA_VISIBLE_DEVICES=0 lerobot-value-infer \
  --dataset.repo_id=local/my_dataset \
  --dataset.root="$ORIG" \
  --dataset.episodes='[0]' \
  --dataset.download_videos=false \
  --inference.reuse_existing_value_field=true \
  --acp.enable=false \
  --acp.value_field=complementary_info.value_ckpt012000 \
  --acp.advantage_field=complementary_info.advantage_ckpt012000 \
  --acp.indicator_field=complementary_info.acp_indicator_ckpt012000 \
  --viz.enable=true \
  --viz.episodes=0 \
  --viz.video_key=observation.images.base \
  --viz.overwrite=true \
  --output_dir="$OUT"
```

## 可选：使用数据集副本

若希望 infer+写回与 viz 在同一份副本上完成，可先复制：

```bash
WORK=/path/to/dataset_copy
cp -a --reflink=auto "$ORIG" "$WORK"
# 然后对 $WORK 运行，并按需加 --inference.write_to_dataset=true
```
