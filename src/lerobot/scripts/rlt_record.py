#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="RLT expert/raw recording entry.")
    parser.add_argument("--mode", choices=["expert", "warmup", "online"], default="expert")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--policy-path", type=str, default=None)
    parser.add_argument("--record-dir", type=Path, required=True)
    parser.add_argument("--left-can-port", type=str, default=None)
    parser.add_argument("--right-can-port", type=str, default=None)
    parser.add_argument("--cameras", nargs="*", default=[])
    parser.add_argument("--control-hz", type=int, default=50)
    parser.add_argument("--vla-horizon", type=int, default=50)
    parser.add_argument("--execution-horizon", type=int, default=10)
    parser.add_argument("--safe-mode", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    args.record_dir.mkdir(parents=True, exist_ok=True)
    if not args.safe_mode and not args.dry_run:
        # 真实采集应复用 lerobot_arx5_infer.py 的 TrainRawEpisodeRecorder 和热键语义。
        # TODO: Need checking!
        raise NotImplementedError("Real RLT recording is not wired yet; pass --safe-mode or --dry-run.")

    manifest = {
        "mode": args.mode,
        "task": args.task,
        "policy_path": args.policy_path,
        "control_hz": args.control_hz,
        "vla_horizon": args.vla_horizon,
        "execution_horizon": args.execution_horizon,
        "safe_mode": args.safe_mode,
        "dry_run": args.dry_run,
        "note": "safe/dry-run only; no motor command was sent.",
    }
    (args.record_dir / "rlt_record_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("RLT record manifest written to %s", args.record_dir)


if __name__ == "__main__":
    main()
