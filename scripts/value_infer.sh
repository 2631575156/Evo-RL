accelerate launch \
  --mixed_precision=bf16 \
  -m lerobot.scripts.lerobot_value_infer  \
  --dataset.repo_id=noetix/socks6000 \
  --dataset.root=/mnt/data2/datasets/lerobot_socks_sft3000_auto1300_vr800/ \
  --inference.checkpoint_path=/mnt/data2/zsj/Evo-RL/outputs/value_train/value_socks6000_unfreeze_all_b16_gpu8/checkpoints/045000/pretrained_model/ \
  --runtime.batch_size=32 \
  --runtime.num_workers=4 \
  --acp.enable=true \
  --acp.positive_ratio=0.3 \
  --acp.length_scale_quantile=0.9 \
  --acp.c_fail_coef=1.0 \
  --acp.value_field=complementary_info.value_pi06_b16_ckpt045000 \
  --acp.advantage_field=complementary_info.advantage_pi06_b16_ckpt045000 \
  --acp.indicator_field=complementary_info.acp_indicator_pi06_b16_ckpt045000 \
  --output_dir=outputs/value_infer/pi06_b16_ckpt045000

