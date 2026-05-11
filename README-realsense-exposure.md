# RealSense 曝光和帧率对齐说明

本文档记录 expert 数据采集和 rollout/infer 数据录制时的 RealSense 曝光、增益、白平衡和相机 FPS 对齐用法。为了减少视觉分布差异，建议 expert 和 rollout 使用同一组相机参数。

## Expert 采集

expert 采集脚本可以在 `scripts/hardware/record_data/run_record_raw_left_dual_socks.sh` 的 `python scripts/hardware/record_data/record_raw_arx_x5.py` 命令后添加：

```bash
    --camera_width 424 \
    --camera_height 240 \
    --camera_fps 60 \
    --camera_auto_exposure False \
    --camera_exposure 8000 \
    --camera_gain 16 \
    --camera_auto_white_balance False \
    --camera_white_balance 4500 \
```

其中：

- `--camera_fps` 是 RealSense 相机实际开流 FPS。
- `--fps` 是数据记录频率，不是相机开流 FPS。

## Rollout / Infer

rollout/infer 脚本可以在 `src/lerobot/scripts/lerobot_arx5_infer.py` 的启动参数中添加：

```bash
--cam-width 424 \
--cam-height 240 \
--fps 60 \
--no-camera-auto-exposure \
--camera-exposure 8000 \
--camera-gain 16 \
--no-camera-auto-white-balance \
--camera-white-balance 4500
```

其中：

- `--fps` 是 RealSense 相机实际开流 FPS。
- `--duration` 主要决定 rollout 的动作执行时间间隔和记录步长。

## 推荐对齐示例

expert：

```bash
--camera_width 424 --camera_height 240 --camera_fps 60 \
--camera_auto_exposure False --camera_exposure 8000 --camera_gain 16 \
--camera_auto_white_balance False --camera_white_balance 4500
```

rollout：

```bash
--cam-width 424 --cam-height 240 --fps 60 \
--no-camera-auto-exposure --camera-exposure 8000 --camera-gain 16 \
--no-camera-auto-white-balance --camera-white-balance 4500
```

## 调参建议

- `camera_exposure` 建议从 `8000`、`10000`、`12000` 试起。
- 白桌面过曝时，降低 `exposure` 或 `gain`。
- 图像太暗时，提高 `exposure` 或 `gain`。
- 最好让 expert 和 rollout 使用同一组分辨率、相机 FPS、曝光、增益和白平衡参数。
