from __future__ import annotations

import logging
import time
from pathlib import Path

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.configs.policies import PreTrainedConfig
from lerobot.robots.arx5_follower.arx5_client import ARX5ArmClient
from lerobot.rlt.runtime_policy import IdentityProcessor, RLTRuntimePolicy
from lerobot.scripts.lerobot_arx5_dual_infer import (
    DEFAULT_LEFT_CAN_PORT,
    DEFAULT_RIGHT_CAN_PORT,
    DUAL_STATE_DIM,
    STATE_KEYS,
    EndEffectorTrajectoryRecorder,
    JointTrajectoryRecorder,
    KeyboardListener,
    LoopState,
    TrainRawEpisodeRecorder,
    _actions_from_chunk,
    _build_dataset_features,
    _build_dual_observation,
    _clip_safe_actions,
    _execute_dual_chunk,
    _home_dual_arms_after_camera_failure,
    _list_realsense_cameras,
    _log_keyboard_help,
    _make_camera_configs,
    _parse_camera_specs,
    _predict_action_chunk_tensor,
    _required_image_slot_names,
    _run_keyboard_command,
    _run_vr_teleop_session,
    _save_chunk_io,
    _visual_image_slot_names,
)
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.errors import DeviceNotConnectedError

logger = logging.getLogger(__name__)


def add_arx5_collect_args(parser) -> None:
    parser.add_argument("--mode", type=str, choices=["rlt", "eval"], required=True)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--base-policy-path", type=str, required=True)
    parser.add_argument("--token-checkpoint", type=Path, required=True)
    parser.add_argument("--policy-checkpoint", type=Path, required=True)
    parser.add_argument("--policy-device", type=str, default=None)
    parser.add_argument("--stats-path", type=Path, default=None)
    parser.add_argument("--exploration-std", type=float, default=None)
    parser.add_argument("--duration", type=float, default=0.02)
    parser.add_argument("--left-can-port", type=str, default=DEFAULT_LEFT_CAN_PORT)
    parser.add_argument("--right-can-port", type=str, default=DEFAULT_RIGHT_CAN_PORT)
    parser.add_argument("--arm-type", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--use-stub", action="store_true")
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=["base:254522071216", "left_wrist:150622073629", "right_wrist:409122272986"],
    )
    parser.add_argument("--use-usb-cams", action="store_true")
    parser.add_argument("--cam-width", type=int, default=640)
    parser.add_argument("--cam-height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--flip-cameras", nargs="*", default=[])
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--safe-mode", action="store_true", default=False)
    parser.add_argument("--max-joint-step", type=float, default=0.02)
    parser.add_argument("--no-keyboard", action="store_true")
    parser.add_argument("--vr-scale-factor", type=float, default=1.5)
    parser.add_argument("--vr-no-camera", action="store_true")
    parser.add_argument("--vr-no-camera-display", action="store_true")
    parser.add_argument("--vr-control-hz", type=int, default=50)
    parser.add_argument("--vr-visualize-placo", action="store_true")
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--eval-record-dir", type=Path, default=None)
    parser.add_argument("--end-traj-dir", type=Path, default=None)
    parser.add_argument("--joint-traj-dir", type=Path, default=None)
    parser.add_argument("--raw-train-record-dir", type=Path, default=None)
    parser.add_argument("--protect-on-disconnect", action="store_true", default=True)
    parser.add_argument("--no-protect-on-disconnect", dest="protect_on_disconnect", action="store_false")


def run_arx5_rlt_collect(args) -> None:
    if args.list_cameras:
        _list_realsense_cameras()
        return
    if not args.task:
        raise ValueError("除非使用 --list-cameras，否则必须提供 --task。")
    if args.safe_mode and args.no_keyboard:
        raise ValueError("安全模式需要键盘控制。")
    if args.mode == "eval" and args.raw_train_record_dir is not None:
        logger.warning("eval 模式默认不并入训练集；已忽略 --raw-train-record-dir。")
        args.raw_train_record_dir = None
    if args.mode == "rlt" and args.raw_train_record_dir is None:
        logger.warning("rlt 模式未指定 --raw-train-record-dir，将只执行策略而不保存 online RL raw 数据。")

    policy_cfg = PreTrainedConfig.from_pretrained(args.base_policy_path)
    state_feature = None if policy_cfg.input_features is None else policy_cfg.input_features.get(f"{OBS_STR}.state")
    action_feature = None if policy_cfg.output_features is None else policy_cfg.output_features.get(ACTION)
    if state_feature is None or state_feature.shape[0] != DUAL_STATE_DIM:
        raise ValueError(f"Dual-arm runtime expects observation.state dim={DUAL_STATE_DIM}.")
    if action_feature is None or action_feature.shape[0] != DUAL_STATE_DIM:
        raise ValueError(f"Dual-arm runtime expects action dim={DUAL_STATE_DIM}.")

    image_slot_names = _visual_image_slot_names(policy_cfg)
    required_image_slot_names = _required_image_slot_names(policy_cfg)
    logger.info("Policy image slots: %s", image_slot_names)
    camera_specs = _parse_camera_specs(args.cameras)
    camera_configs = _make_camera_configs(
        required_image_slot_names=required_image_slot_names,
        camera_specs=camera_specs,
        use_usb_cams=args.use_usb_cams,
        width=args.cam_width,
        height=args.cam_height,
        fps=args.fps,
        flipped_cameras=set(args.flip_cameras),
    )
    cameras = make_cameras_from_configs(camera_configs)
    camera_names = list(cameras)
    dataset_features = _build_dataset_features(camera_configs)

    left_arm = ARX5ArmClient(
        can_port=args.left_can_port,
        arm_type=args.arm_type,
        use_stub=args.use_stub,
        recorded_pose_path=Path("checkpoints/left_recorded_pose.json"),
    )
    right_arm = ARX5ArmClient(
        can_port=args.right_can_port,
        arm_type=args.arm_type,
        use_stub=args.use_stub,
        recorded_pose_path=Path("checkpoints/right_recorded_pose.json"),
    )
    policy = RLTRuntimePolicy(
        base_policy_path=args.base_policy_path,
        token_checkpoint=args.token_checkpoint,
        policy_checkpoint=args.policy_checkpoint,
        device=args.policy_device,
        stats_path=args.stats_path,
        deterministic=args.mode == "eval",
        exploration_std=args.exploration_std,
    )
    identity = IdentityProcessor()
    raw_recorder = None
    if args.raw_train_record_dir is not None:
        raw_recorder = TrainRawEpisodeRecorder(
            raw_record_root=args.raw_train_record_dir,
            action_keys=STATE_KEYS,
            camera_names=camera_names,
            task=args.task,
            dt_s=args.duration,
            image_save_size_hw=(args.cam_height, args.cam_width),
        )
    end_traj_recorder = EndEffectorTrajectoryRecorder(args.end_traj_dir) if args.end_traj_dir is not None else None
    joint_traj_recorder = JointTrajectoryRecorder(args.joint_traj_dir) if args.joint_traj_dir is not None else None
    keyboard = None if args.no_keyboard else KeyboardListener()
    state = LoopState.RUNNING if keyboard is None else LoopState.STOPPED
    request_next_chunk = keyboard is None or not args.safe_mode
    running = True
    record_dir = args.record_dir or (args.eval_record_dir if args.mode == "eval" else None)
    round_index = 0

    try:
        for name, camera in cameras.items():
            logger.info("Connecting camera '%s'.", name)
            camera.connect()
        if keyboard is not None:
            logger.info("正在将双臂 ARX5 归零。")
            left_arm.go_home()
            right_arm.go_home()
            time.sleep(2.0)
            left_arm.hold_position()
            right_arm.hold_position()
            _log_keyboard_help(args.safe_mode)
        policy.reset()
        identity.reset()

        while running:
            if keyboard is not None:
                key = keyboard.get_key()
                state, request_next_chunk, running, vr_req = _run_keyboard_command(
                    key=key,
                    left_arm=left_arm,
                    right_arm=right_arm,
                    state=state,
                    safe_mode=args.safe_mode,
                    request_next_chunk=request_next_chunk,
                    recorder=raw_recorder,
                    end_traj_recorder=end_traj_recorder,
                    joint_traj_recorder=joint_traj_recorder,
                )
                if vr_req:
                    left_arm, right_arm = _run_vr_teleop_session(
                        left_arm=left_arm,
                        right_arm=right_arm,
                        cameras=cameras,
                        camera_names=camera_names,
                        camera_specs=camera_specs,
                        keyboard=keyboard,
                        args=args,
                        recorder=raw_recorder,
                    )
                    policy.reset()
                    state = LoopState.STOPPED
                    request_next_chunk = False if args.safe_mode else True
                    continue
            if not running:
                break
            if state != LoopState.RUNNING or (args.safe_mode and not request_next_chunk):
                time.sleep(0.05)
                continue

            try:
                observation = _build_dual_observation(left_arm=left_arm, right_arm=right_arm, cameras=cameras)
            except (DeviceNotConnectedError, TimeoutError, RuntimeError) as error:
                _home_dual_arms_after_camera_failure(left_arm=left_arm, right_arm=right_arm, error=error)
                break

            action_chunk = _predict_action_chunk_tensor(
                robot_observation=observation,
                dataset_features=dataset_features,
                policy=policy,
                preprocessor=identity,
                postprocessor=identity,
                device=policy.device,
                task=args.task,
                robot_type="arx5_dual",
                use_amp=bool(getattr(policy_cfg, "use_amp", True)),
            )
            actions = _actions_from_chunk(
                action_chunk=action_chunk,
                dataset_features=dataset_features,
                execution_horizon=policy.cfg.chunk_length,
            )
            current_state = [float(observation[key]) for key in STATE_KEYS]
            if args.safe_mode:
                actions = _clip_safe_actions(actions, current_state=current_state, max_joint_step=args.max_joint_step)
            if record_dir is not None:
                round_dir = _save_chunk_io(
                    record_dir=record_dir,
                    round_index=round_index,
                    observation=observation,
                    state=current_state,
                    actions=actions,
                    camera_names=camera_names,
                )
                logger.info("已将 chunk %d 保存至 %s", round_index, round_dir)
                round_index += 1
            if raw_recorder is not None and raw_recorder.recording_active:
                raw_recorder.start_policy_segment()
            state, request_next_chunk, running = _execute_dual_chunk(
                left_arm=left_arm,
                right_arm=right_arm,
                cameras=cameras,
                actions=actions,
                step_duration_s=args.duration,
                keyboard=keyboard,
                safe_mode=args.safe_mode,
                recorder=raw_recorder,
                end_traj_recorder=end_traj_recorder,
                joint_traj_recorder=joint_traj_recorder,
            )
            request_next_chunk = False if args.safe_mode else True
    finally:
        if raw_recorder is not None:
            raw_recorder.finish_active_segment()
        if keyboard is not None:
            keyboard.restore()
        for camera in cameras.values():
            if camera.is_connected:
                camera.disconnect()
        if args.protect_on_disconnect:
            left_arm.protect_mode()
            right_arm.protect_mode()
        if end_traj_recorder is not None:
            end_traj_recorder.save()
        if joint_traj_recorder is not None:
            joint_traj_recorder.save()

