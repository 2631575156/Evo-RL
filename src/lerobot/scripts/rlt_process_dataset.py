#!/usr/bin/env python3

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="RLT raw 数据处理入口：复用现有 ARX5 raw -> LeRobot 流程。")
    parser.add_argument("--raw-record-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--robot-type", type=str, default="arx_x5_dual")
    parser.add_argument("--merged-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-missing-success", action="store_true")
    parser.add_argument("--action-dim", type=int, default=14)
    parser.add_argument("--state-dim", type=int, default=14)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    if args.action_dim != args.state_dim:
        # 当前 ARX5 raw converter 按同一组 joint keys 构造 action/state。
        # TODO: Need checking!
        raise ValueError("当前 ARX5 RLT 实现假设 action_dim == state_dim。# TODO: Need checking!")

    raw_record_dir = args.raw_record_dir.resolve()
    merged_dir = (
        args.merged_dir.resolve()
        if args.merged_dir is not None
        else raw_record_dir.with_name(raw_record_dir.name + "_rlt_merged")
    )
    output_root = args.output_root.resolve()

    if args.overwrite:
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        if output_root.exists():
            shutil.rmtree(output_root)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.merge_arx5_raw_train_segments",
            "--raw-record-dir",
            str(raw_record_dir),
            "--output-dir",
            str(merged_dir),
            *(["--overwrite"] if args.overwrite else []),
        ],
        check=True,
    )

    if not args.skip_missing_success:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "lerobot.scripts.prune_arx5_raw_train_missing_success",
                "--raw-record-dir",
                str(merged_dir),
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.convert_arx5_raw_train_to_lerobot_dataset",
            "--raw-record-dir",
            str(merged_dir),
            "--output-root",
            str(output_root),
            "--repo-id",
            args.repo_id,
            "--robot-type",
            args.robot_type,
            *(["--skip-missing-success"] if args.skip_missing_success else []),
        ],
        check=True,
    )
    logger.info("RLT dataset written to %s", output_root)


if __name__ == "__main__":
    main()
