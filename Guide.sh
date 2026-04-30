# ===========================================================================
# 单臂
python src/lerobot/scripts/lerobot_arx5_infer.py  \
   --execution-horizon 25 \
   --task "Put the slippers on the shelf"  \
   --policy-path checkpoints/pi05_slipper_test0/  \
   --cameras front:335122271555 wrist:409122272986  \
   --record-dir /home/user/workspace/whs/Evo-RL/inference_records --safe-mode
   
# 双臂   
python -m lerobot.scripts.lerobot_arx5_dual_infer   \
--task "Fold the towel and put it on the edge of the table"   \
--policy-path checkpoints/dual_towel/pretrained_model/   \
--left-can-port can0   --right-can-port can1   \
--cameras   base:150622073629     left_wrist:352122273179     right_wrist:409122272986 


# ===========================================================================
# RTC 真机推理  20hz  推理耗时140ms  实际执行16步 

# 单臂 RTC
python src/lerobot/scripts/lerobot_arx5_infer.py  \
   --task "Put the slippers on the shelf"  \
   --policy-path checkpoints/pi05_slipper_test0/  \
   --cameras front:335122271555 wrist:409122272986  \
   --record-dir /home/user/workspace/whs/Evo-RL/inference_records \
   --duration 0.05 \
   --RTC \
   --execution-horizon 25 \
   --rtc-s-min 10 \
   --rtc-latency-buffer-len 8 \
   --rtc-latency-default-steps 10 \
   --rtc-max-guidance-weight 10.0 \
   --rtc-prefix-attention-schedule EXP \
   --safe-mode

# 双臂 RTC
# 20Hz => 50ms/step；140ms 推理延迟约等于 3 steps。
# 若当前 chunk 实际执行步数为 16，且执行 10 步后触发重规划，
# 则第一次可用于 RTC 融合的剩余窗口约为 16 - 10 = 6 steps。
python -u -m lerobot.scripts.lerobot_arx5_dual_infer_rtc   \
--task "Fold the towel and put it on the edge of the table"   \
--policy-path checkpoints/dual_towel/pretrained_model/   \
--left-can-port can0   --right-can-port can1   \
--cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
--duration 0.05 \
--RTC \
--execution-horizon 6 \
--rtc-s-min 10 \
--rtc-latency-buffer-len 8 \
--rtc-latency-default-steps 3 \
--rtc-max-guidance-weight 10.0 \
--rtc-prefix-attention-schedule EXP

# RTC 参数说明
# --execution-horizon:
# RTC 重叠窗口大小。越大越平滑，越小越灵敏。
#
# --rtc-s-min:
# 当前 chunk 至少先执行多少步后，后台才开始下一次 RTC 重规划。
# 越小越早重规划，越大越保守。
#
# --rtc-latency-buffer-len:
# 用最近多少次重规划耗时来估计推理延迟。脚本内部会保守使用这段历史中的较大延迟。
#
# --rtc-latency-default-steps:
# 冷启动时还没有历史统计，先假设推理会延迟多少个控制步。
#
# --rtc-max-guidance-weight:
# RTC 约束强度。越大越强制新 chunk 前部贴合旧 chunk 尾部，动作更平滑，但反应更保守。
