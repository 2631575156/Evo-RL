#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Add a constant ACP advantage indicator column to a LeRobot dataset.

The added column is consumed by `lerobot.rl.acp_hook.ACPPromptHook`:
- column name: `complementary_info.acp_indicator` by default (matches
  `ACPConfig.indicator_field` default).
- dtype: int64 (the hook rejects bool/float).
- value: 0 or 1, identical for every frame. Default 1 → forces I=True
  (i.e. every prompt is suffixed with "Advantage: positive" during training).

Typical use to align with the π*0.6 / RECAP first task fine-tune step:

    lerobot-add-acp-indicator \
      --repo_id=<original_repo_id> \
      --root=<original_local_root> \
      --value=1

then run training on the produced `<root>_acp` dataset with:

    lerobot-train ... \
      --dataset.repo_id=<original_repo_id>_acp \
      --dataset.root=<original_local_root>_acp \
      --acp.enable=true \
      --acp.indicator_dropout_prob=0.30
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lerobot.configs import parser
from lerobot.datasets.dataset_tools import add_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.utils import init_logging

DEFAULT_INDICATOR_FIELD = "complementary_info.acp_indicator"


@dataclass
class AddACPIndicatorConfig:
    repo_id: str
    root: str | None = None
    output_repo_id: str | None = None
    output_dir: str | None = None
    indicator_field: str = DEFAULT_INDICATOR_FIELD
    value: int = 1


@parser.wrap()
def add_acp_indicator(cfg: AddACPIndicatorConfig) -> LeRobotDataset:
    init_logging()

    if cfg.value not in (0, 1):
        raise ValueError(
            f"'value' must be 0 or 1 to satisfy ACP indicator constraints, got {cfg.value}."
        )
    if not cfg.indicator_field:
        raise ValueError("'indicator_field' must be a non-empty column name.")

    dataset = LeRobotDataset(cfg.repo_id, root=cfg.root)

    if cfg.indicator_field in dataset.features:
        raise ValueError(
            f"Feature '{cfg.indicator_field}' already exists in dataset '{cfg.repo_id}'. "
            "Remove it first or pick a different '--indicator_field'."
        )

    num_frames = dataset.num_frames
    if num_frames <= 0:
        raise ValueError(f"Dataset '{cfg.repo_id}' has no frames.")

    values = np.full((num_frames, 1), int(cfg.value), dtype=np.int64)
    feature_info = {"dtype": "int64", "shape": (1,), "names": ["acp_indicator"]}

    output_repo_id = cfg.output_repo_id or f"{cfg.repo_id}_acp"
    output_dir = Path(cfg.output_dir) if cfg.output_dir is not None else None
    if output_dir is None and cfg.root is not None:
        src_root = Path(cfg.root)
        output_dir = src_root.parent / f"{src_root.name}_acp"

    logging.info(
        "Adding ACP indicator '%s' = %d to %d frames. Output: %s (repo_id=%s)",
        cfg.indicator_field,
        int(cfg.value),
        num_frames,
        str(output_dir) if output_dir is not None else "<default HF cache>",
        output_repo_id,
    )

    new_dataset = add_features(
        dataset=dataset,
        features={cfg.indicator_field: (values, feature_info)},
        output_dir=output_dir,
        repo_id=output_repo_id,
    )

    logging.info("Wrote ACP-tagged dataset to %s", new_dataset.root)
    return new_dataset


def main():
    add_acp_indicator()


if __name__ == "__main__":
    main()
