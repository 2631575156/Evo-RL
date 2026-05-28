lerobot-value-infer \
  --dataset.root=/mnt/data3/dataset/lerobot_socks_sft3000_auto1300_vr800 \
  --dataset.repo_id=noetix/socks6000 \
  --inference.checkpoint_path=/mnt/data2/zsj/Evo-RL/outputs/value_train/value_socks6000_freeze_vision_b16_lr2_fail95/checkpoints/045000/pretrained_model \
  --acp.enable=false \
  --viz.enable=true \
  --viz.episodes=493,495,568,667,694,706,755,760,797,834,843,868,1201,1266,1274,1318,1331,1531,1818,1919 \
  --viz.video_key=observation.images.base \
  --output_dir=outputs/value_viz/socks6000_freeze_b16_lr2_fail95/ckpt45/auto
