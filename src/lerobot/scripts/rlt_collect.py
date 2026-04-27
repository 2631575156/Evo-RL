#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging

from lerobot.rlt.arx5_collect import add_arx5_collect_args, run_arx5_rlt_collect


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect or evaluate real-robot RLT data on dual ARX5.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_arx5_collect_args(parser)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    args = build_parser().parse_args()
    run_arx5_rlt_collect(args)


if __name__ == "__main__":
    main()

