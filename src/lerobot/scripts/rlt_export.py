#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


def _copy_required(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RLT token/actor/config/stats into one directory.")
    parser.add_argument("--policy-path", type=str, required=True)
    parser.add_argument("--token-path", type=Path, required=True)
    parser.add_argument("--actor-path", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--stats-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _copy_required(args.token_path, args.output_dir / "rlt_token.pt")
    _copy_required(args.actor_path, args.output_dir / "actor.pt")
    _copy_required(args.config_path, args.output_dir / "rlt_config.json")
    _copy_required(args.stats_path, args.output_dir / "stats.json")
    manifest = {
        "base_policy_path": args.policy_path,
        "token": "rlt_token.pt",
        "actor": "actor.pt",
        "config": "rlt_config.json",
        "stats": "stats.json",
        "note": "加载时需同时提供 base PI05 policy；本导出目录不复制大型 VLA 权重。",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Exported RLT policy bundle to %s", args.output_dir)


if __name__ == "__main__":
    main()
