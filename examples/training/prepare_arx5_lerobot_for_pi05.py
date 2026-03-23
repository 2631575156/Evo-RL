#!/usr/bin/env python3
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Rename flat LeRobot columns (image / wrist_image / state / actions) to pi05-friendly keys
so `batch_to_transition` and pi05 processors see `observation.*` and `action`.

Requires LeRobot **v3.0** layout (run `python -m lerobot.datasets.v30.convert_dataset_v21_to_v30`
with `--push-to-hub=false` first if `meta/info.json` still says v2.1).

Optionally merges OpenPI `norm_stats.json` (state/actions with mean/std/q01/q99) into
`meta/stats.json` under `observation.state` and `action`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from lerobot.datasets.utils import DATA_DIR, load_info, load_stats, write_info, write_stats


DEFAULT_COLUMN_MAP: dict[str, str] = {
    "image": "observation.images.base_0_rgb",
    "wrist_image": "observation.images.left_wrist_0_rgb",
    "state": "observation.state",
    "actions": "action",
}


def remap_info_features(info: dict, column_map: dict[str, str]) -> dict:
    feats = info.get("features", {})
    new_feats: dict = {}
    for key, spec in feats.items():
        new_key = column_map.get(key, key)
        if new_key in new_feats:
            raise ValueError(f"Feature key collision when remapping: {new_key}")
        new_feats[new_key] = spec
    out = dict(info)
    out["features"] = new_feats
    return out


def rename_parquet_columns(path: Path, column_map: dict[str, str]) -> bool:
    table = pq.read_table(path)
    names = table.column_names
    new_names = [column_map.get(c, c) for c in names]
    if names == new_names:
        return False
    renamed = table.rename_columns(new_names)
    pq.write_table(renamed, path)
    return True


def merge_openpi_norm_stats(
    stats: dict | None, openpi_path: Path
) -> dict:
    raw = json.loads(openpi_path.read_text())
    block = raw.get("norm_stats") or raw
    st = block["state"]
    act = block["actions"]
    out = dict(stats) if stats else {}
    out["observation.state"] = {
        "mean": st["mean"],
        "std": st["std"],
        "q01": st["q01"],
        "q99": st["q99"],
    }
    out["action"] = {
        "mean": act["mean"],
        "std": act["std"],
        "q01": act["q01"],
        "q99": act["q99"],
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Dataset root (directory that contains meta/ and data/).",
    )
    p.add_argument(
        "--openpi-norm-stats",
        type=Path,
        default=None,
        help="Optional OpenPI norm_stats.json to merge into meta/stats.json.",
    )
    args = p.parse_args()
    root: Path = args.dataset_root.resolve()
    meta = root / "meta"
    data_root = root / DATA_DIR
    if not meta.is_dir():
        raise SystemExit(f"Missing meta/: {meta}")
    if not data_root.is_dir():
        raise SystemExit(f"Missing data/: {data_root} (dataset incomplete or not converted to v3 yet)")

    info = load_info(root)
    ver = info.get("codebase_version")
    if ver != "v3.0":
        raise SystemExit(
            f"Expected meta/info.json codebase_version 'v3.0', got {ver!r}. "
            "Convert v2.1 -> v3.0 first, e.g.\n"
            "  python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 "
            "--repo-id=<folder_name> --root=<parent_of_folder> --push-to-hub=false"
        )

    parquet_files = sorted(data_root.rglob("*.parquet"))
    if not parquet_files:
        raise SystemExit(f"No parquet files under {data_root}")

    changed = 0
    for fpath in parquet_files:
        if rename_parquet_columns(fpath, DEFAULT_COLUMN_MAP):
            changed += 1

    new_info = remap_info_features(info, DEFAULT_COLUMN_MAP)
    write_info(new_info, root)

    stats = load_stats(root)
    if args.openpi_norm_stats is not None:
        stats = merge_openpi_norm_stats(stats, args.openpi_norm_stats.resolve())
    if stats:
        write_stats(stats, root)

    print(f"Updated info.json feature keys; rewritten {changed} / {len(parquet_files)} parquet files.")
    if args.openpi_norm_stats:
        print(f"Merged OpenPI stats from {args.openpi_norm_stats}")
    elif stats is None or not stats:
        print("No meta/stats.json written (none on disk and no --openpi-norm-stats).")


if __name__ == "__main__":
    main()
