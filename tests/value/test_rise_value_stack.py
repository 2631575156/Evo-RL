#!/usr/bin/env python

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from lerobot.configs.value_train import ValueTargetsConfig
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.values.rise.configuration_rise import RiseValueConfig
from lerobot.values.rise.modeling_rise import (
    RISE_EPISODE_LENGTH_KEY,
    RISE_FRAME_INDEX_KEY,
    RISE_FRAME_INDEX_PROGRESS_KEY,
    RISE_IS_FAILURE_KEY,
    RISE_PROGRESS_LOSS_MASK_KEY,
    RISE_TD_LOSS_MASK_KEY,
    RiseValuePolicy,
)
from lerobot.values.rise.processor_rise import (
    RISE_IMAGE_PREFIX,
    RISE_STATE_KEY,
    RISE_TOKENIZED_PROMPT_KEY,
    RISE_TOKENIZED_PROMPT_MASK_KEY,
    RiseFinalizeObservationProcessorStep,
    RisePrepareImagesProcessorStep,
    RiseQuantileNormalizeProcessorStep,
    rise_batch_to_transition,
)
from lerobot.processor.core import TransitionKey
from lerobot.values.rise.vendor_setup import ensure_openpi_value_path


class _FakeNormStats:
    def __init__(self, dim: int):
        self.q01 = np.zeros(dim, dtype=np.float32)
        self.q99 = np.ones(dim, dtype=np.float32)


def test_rise_config_delta_indices():
    cfg = RiseValueConfig(n_future=1, action_horizon=50)
    assert cfg.observation_delta_indices == [0, 1]
    assert cfg.action_delta_indices == list(range(50))


def test_rise_config_trajectory_loss_types():
    cfg = RiseValueConfig(device="cpu")
    assert cfg.progress_trajectory_types == ["expert"]
    assert cfg.td_trajectory_types == ["expert", "autonomous"]

    with pytest.raises(ValueError):
        RiseValueConfig(device="cpu", progress_trajectory_types=[])

    with pytest.raises(ValueError):
        RiseValueConfig(device="cpu", td_trajectory_types=["invalid"])


def test_rise_batch_to_transition_preserves_metadata():
    batch = {
        OBS_STATE: torch.zeros(2, 4),
        ACTION: torch.zeros(2, 50, 4),
        "task": ["pick", "place"],
        "index": torch.tensor([0, 1]),
        RISE_FRAME_INDEX_KEY: torch.tensor([3.0, 7.0]),
        RISE_IS_FAILURE_KEY: torch.tensor([False, True]),
    }
    transition = rise_batch_to_transition(batch)
    observation = transition[TransitionKey.OBSERVATION]
    assert RISE_FRAME_INDEX_KEY in observation
    assert RISE_IS_FAILURE_KEY in observation


@pytest.fixture
def rise_policy():
    mock_pi0 = MagicMock(TD_learning=True, target_model=None)
    with patch("lerobot.values.rise.modeling_rise.ensure_openpi_value_path"):
        import sys
        import types

        pi0_module = types.ModuleType("openpi_value.models_pytorch.pi0_pytorch")
        pi0_module.PI0Pytorch = MagicMock(return_value=mock_pi0)
        with patch.dict(sys.modules, {"openpi_value.models_pytorch.pi0_pytorch": pi0_module}):
            policy = RiseValuePolicy(RiseValueConfig(device="cpu"))
            policy.pi0 = mock_pi0
            yield policy


        RISE_FRAME_INDEX_KEY: torch.tensor([3.0, 7.0]),
        RISE_IS_FAILURE_KEY: torch.tensor([False, True]),
        RISE_PROGRESS_LOSS_MASK_KEY: torch.tensor([1.0, 0.0]),
        RISE_TD_LOSS_MASK_KEY: torch.tensor([1.0, 1.0]),
    }
    transition = rise_batch_to_transition(batch)
    observation = transition[TransitionKey.OBSERVATION]
    assert RISE_FRAME_INDEX_KEY in observation
    assert RISE_IS_FAILURE_KEY in observation
    assert RISE_PROGRESS_LOSS_MASK_KEY in observation
    assert RISE_TD_LOSS_MASK_KEY in observation


def test_rise_training_hook_trajectory_loss_masks(rise_policy):
    policy = rise_policy

    class _Episodes:
        column_names = ["episode_index", "length", "episode_success"]

        def __getitem__(self, key):
            return {
                "episode_index": [0],
                "length": [10],
                "episode_success": ["failure"],
            }[key]

        def __len__(self):
            return 1

    dataset = MagicMock()
    dataset.hf_dataset.with_format.return_value = MagicMock(__len__=lambda _: 1)
    dataset.meta.episodes.with_format.return_value = _Episodes()

    hook = policy.build_training_raw_batch_hook(dataset, ValueTargetsConfig())
    batch = {
        "frame_index": torch.tensor([4, 5, 6]),
        "episode_index": torch.tensor([0, 0, 0]),
        "trajectory_type": ["expert", "autonomous", "intervention"],
    }
    out = hook(batch, step=0)

    assert out[RISE_PROGRESS_LOSS_MASK_KEY].tolist() == [1.0, 0.0, 0.0]
    assert out[RISE_TD_LOSS_MASK_KEY].tolist() == [1.0, 1.0, 0.0]
    assert out[RISE_IS_FAILURE_KEY].tolist() == [True, True, True]


def test_rise_training_hook_requires_trajectory_type(rise_policy):
    policy = rise_policy

    class _Episodes:
        column_names = ["episode_index", "length", "episode_success"]

        def __getitem__(self, key):
            return {
                "episode_index": [0],
                "length": [10],
                "episode_success": ["success"],
            }[key]

        def __len__(self):
            return 1

    dataset = MagicMock()
    dataset.hf_dataset.with_format.return_value = MagicMock(__len__=lambda _: 1)
    dataset.meta.episodes.with_format.return_value = _Episodes()
    hook = policy.build_training_raw_batch_hook(dataset, ValueTargetsConfig())

    with pytest.raises(ValueError, match="trajectory_type"):
        hook({"frame_index": torch.tensor([0]), "episode_index": torch.tensor([0])}, step=0)


def test_rise_training_hook_metadata(rise_policy):
    policy = rise_policy

    class _Episodes:
        column_names = ["episode_index", "length", "episode_success"]

        def __getitem__(self, key):
            return {
                "episode_index": [0],
                "length": [10],
                "episode_success": ["failure"],
            }[key]

        def __len__(self):
            return 1

    dataset = MagicMock()
    dataset.hf_dataset.with_format.return_value = MagicMock(__len__=lambda _: 1)
    dataset.meta.episodes.with_format.return_value = _Episodes()

    hook = policy.build_training_raw_batch_hook(dataset, ValueTargetsConfig())
    batch = {
        "frame_index": torch.tensor([4, 5]),
        "episode_index": torch.tensor([0, 0]),
        "trajectory_type": ["expert", "expert"],
    }
    out = hook(batch, step=0)

    assert torch.equal(out[RISE_FRAME_INDEX_KEY], torch.tensor([4.0, 5.0]))
    assert torch.equal(out[RISE_EPISODE_LENGTH_KEY], torch.tensor([10.0, 10.0]))
    assert out[RISE_IS_FAILURE_KEY].tolist() == [True, True]
    assert out[RISE_FRAME_INDEX_PROGRESS_KEY].tolist() == [4.0, 5.0]


def test_rise_prepare_images_delta_stack():
    step = RisePrepareImagesProcessorStep(
        camera_features=["observation.images.top_head"],
        camera_rename_map={"top_head": "base"},
        n_future=1,
    )
    images = torch.zeros(2, 2, 3, 8, 8)
    transition = {
        TransitionKey.OBSERVATION: {"observation.images.top_head": images},
        TransitionKey.ACTION: torch.zeros(2, 50, 4),
        TransitionKey.COMPLEMENTARY_DATA: {"task": ["a", "b"]},
    }
    out = step(transition)
    observation = out[TransitionKey.OBSERVATION]
    assert f"{RISE_IMAGE_PREFIX}base_0_rgb" in observation
    assert f"{RISE_IMAGE_PREFIX}base_1_rgb" in observation
    assert observation[f"{RISE_IMAGE_PREFIX}base_0_rgb"].shape == (2, 3, 8, 8)


def test_rise_quantile_normalize_and_finalize():
    norm_stats = {"state": _FakeNormStats(4), "actions": _FakeNormStats(4)}
    norm_step = RiseQuantileNormalizeProcessorStep(
        norm_stats=norm_stats,
        state_feature=OBS_STATE,
        action_key=ACTION,
        max_state_dim=4,
    )
    finalize_step = RiseFinalizeObservationProcessorStep(state_feature=OBS_STATE)

    transition = {
        TransitionKey.OBSERVATION: {OBS_STATE: torch.full((2, 4), 0.5)},
        TransitionKey.ACTION: torch.full((2, 50, 4), 0.5),
        TransitionKey.COMPLEMENTARY_DATA: {"task": ["a", "b"]},
    }
    transition = norm_step(transition)
    transition = finalize_step(transition)
    observation = transition[TransitionKey.OBSERVATION]
    assert RISE_STATE_KEY in observation
    assert torch.allclose(observation[OBS_STATE], torch.zeros(2, 4))


def test_rise_policy_forward_and_update_with_mock_pi0(rise_policy):
    cfg = RiseValueConfig(device="cpu", action_horizon=2, action_dim=4, value_TD_learning=True)
    policy = rise_policy

    mock_loss = torch.tensor([1.0, 2.0], requires_grad=True)
    mock_aux = {"loss_value": torch.tensor(1.5)}

    mock_pi0 = MagicMock()
    mock_pi0.return_value = (mock_loss, mock_aux)
    mock_pi0.TD_learning = True
    mock_pi0.target_model = MagicMock()
    policy.pi0 = mock_pi0
    policy._td_learning = True

    batch = {
        f"{RISE_IMAGE_PREFIX}base_0_rgb": torch.zeros(2, 3, 8, 8),
        f"{RISE_IMAGE_PREFIX}base_1_rgb": torch.zeros(2, 3, 8, 8),
        RISE_STATE_KEY: torch.zeros(2, 4),
        RISE_TOKENIZED_PROMPT_KEY: torch.zeros(2, 8, dtype=torch.int64),
        RISE_TOKENIZED_PROMPT_MASK_KEY: torch.ones(2, 8, dtype=torch.bool),
        RISE_FRAME_INDEX_KEY: torch.tensor([0.0, 1.0]),
        RISE_FRAME_INDEX_PROGRESS_KEY: torch.tensor([0.0, 1.0]),
        RISE_EPISODE_LENGTH_KEY: torch.tensor([10.0, 10.0]),
        RISE_IS_FAILURE_KEY: torch.tensor([False, False]),
        RISE_PROGRESS_LOSS_MASK_KEY: torch.tensor([1.0, 1.0]),
        RISE_TD_LOSS_MASK_KEY: torch.tensor([1.0, 1.0]),
        ACTION: torch.zeros(2, 2, 4),
    }
    batch["action"] = batch[ACTION]

    loss, output = policy.forward(batch)
    assert loss.item() == pytest.approx(1.5)
    assert "loss_value" in output

    policy.update()
    mock_pi0.update_target_network.assert_called_once()


def test_rise_save_pretrained_writes_target(rise_policy, tmp_path: Path):
    policy = rise_policy
    policy.pi0.target_model = MagicMock()

    with patch("safetensors.torch.save_model") as save_model:
        policy.save_pretrained(tmp_path)
    assert save_model.call_count == 2


def test_openpi_value_vendor_import():
    ensure_openpi_value_path()
    from openpi_value.models.model import Observation
    from openpi_value.shared import normalize as rise_normalize

    assert Observation is not None
    assert hasattr(rise_normalize, "RunningStats")


def test_value_train_accepts_rise_type(tmp_path: Path):
    from lerobot.configs.value_train import ValueTrainPipelineConfig
    from lerobot.configs.default import DatasetConfig

    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    (stats_dir / "norm_stats.json").write_text(
        json.dumps(
            {
                "norm_stats": {
                    "state": {
                        "mean": [0.0, 0.0],
                        "std": [1.0, 1.0],
                        "q01": [0.0, 0.0],
                        "q99": [1.0, 1.0],
                    },
                    "actions": {
                        "mean": [0.0, 0.0],
                        "std": [1.0, 1.0],
                        "q01": [0.0, 0.0],
                        "q99": [1.0, 1.0],
                    },
                }
            }
        )
    )

    cfg = ValueTrainPipelineConfig(
        dataset=DatasetConfig(repo_id="dummy"),
        value=RiseValueConfig(norm_stats_path=str(stats_dir), device="cpu"),
        output_dir=tmp_path / "run",
    )
    cfg.validate()
    assert cfg.value.type == "rise"
