#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate exported/checkpointed RLT policy.")
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--policy-path", type=str, default=None)
    parser.add_argument("--token-path", type=Path, default=None)
    parser.add_argument("--actor-path", type=Path, default=None)
    parser.add_argument("--stats-path", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--deterministic", type=_str_to_bool, default=True)
    parser.add_argument("--left-can-port", type=str, default=None)
    parser.add_argument("--right-can-port", type=str, default=None)
    parser.add_argument("--cameras", nargs="*", default=[])
    parser.add_argument("--control-hz", type=int, default=50)
    parser.add_argument("--vla-horizon", type=int, default=50)
    parser.add_argument("--chunk-length", type=int, default=10)
    parser.add_argument("--record-dir", type=Path, required=True)
    parser.add_argument("--safe-mode", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    if not args.safe_mode and not args.dry_run:
        # 真实评估需连接 ARX5 runtime 并由人工/脚本写入 episode_success。
        # TODO: Need checking!
        raise NotImplementedError("Real RLT evaluation is not wired yet; pass --safe-mode or --dry-run.")

    args.record_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "episodes": args.episodes,
        "success_rate": 0.0,
        "mean_episode_length": 0.0,
        "throughput_per_10min": 0.0,
        "deterministic": bool(args.deterministic),
        "safe_mode": args.safe_mode,
        "dry_run": args.dry_run,
    }
    (args.record_dir / "rlt_eval_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("RLT eval metrics written to %s", args.record_dir / "rlt_eval_metrics.json")


if __name__ == "__main__":
    main()
