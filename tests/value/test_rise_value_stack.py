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
    _normalize_hf_repo_id,
    _resolve_rise_checkpoint_files,
    is_rise_value_checkpoint,
)
from lerobot.values.rise.processor_rise import (
    RISE_IMAGE_PREFIX,
    RISE_STATE_KEY,
    RISE_TOKENIZED_PROMPT_KEY,
    RISE_TOKENIZED_PROMPT_MASK_KEY,
    RiseFinalizeObservationProcessorStep,
    RisePrepareImagesProcessorStep,
    RiseQuantileNormalizeProcessorStep,
    _dataset_stats_to_rise_norm_stats,
    build_rise_pi05_full_prompt,
    build_rise_task_only_prompt,
    make_rise_pre_post_processors,
    inspect_rise_prompt_tokenization,
    RisePreparePromptProcessorStep,
    resolve_rise_norm_stats,
    rise_batch_to_transition,
    select_state_for_rise_prompt,
)
from lerobot.processor.core import TransitionKey
from lerobot.values.rise.vendor_setup import ensure_openpi_value_path


class _FakeNormStats:
    def __init__(self, dim: int):
        self.q01 = np.zeros(dim, dtype=np.float32)
        self.q99 = np.ones(dim, dtype=np.float32)


def _make_lerobot_dataset_stats(dim: int) -> dict[str, dict[str, torch.Tensor]]:
    return {
        OBS_STATE: {
            "mean": torch.zeros(dim),
            "std": torch.ones(dim),
            "q01": torch.zeros(dim),
            "q99": torch.ones(dim),
        },
        ACTION: {
            "mean": torch.zeros(dim),
            "std": torch.ones(dim),
            "q01": torch.zeros(dim),
            "q99": torch.ones(dim),
        },
    }


def test_dataset_stats_to_rise_norm_stats_pads_and_maps_keys():
    dataset_stats = _make_lerobot_dataset_stats(2)
    rise_stats = _dataset_stats_to_rise_norm_stats(
        dataset_stats,
        state_feature=OBS_STATE,
        action_key=ACTION,
        action_dim=4,
    )
    assert set(rise_stats) == {"state", "actions"}
    assert rise_stats["state"].q01.shape == (4,)
    assert rise_stats["actions"].q99.shape == (4,)
    np.testing.assert_allclose(rise_stats["state"].q01[:2], 0.0)
    np.testing.assert_allclose(rise_stats["state"].q01[2:], 0.0)


def test_dataset_stats_to_rise_norm_stats_missing_quantiles_raises():
    dataset_stats = {
        OBS_STATE: {"mean": torch.zeros(2), "std": torch.ones(2)},
        ACTION: {"mean": torch.zeros(2), "std": torch.ones(2), "q01": torch.zeros(2), "q99": torch.ones(2)},
    }
    with pytest.raises(ValueError, match="missing q01/q99"):
        _dataset_stats_to_rise_norm_stats(
            dataset_stats,
            state_feature=OBS_STATE,
            action_key=ACTION,
            action_dim=4,
        )


def test_resolve_rise_norm_stats_prefers_norm_stats_path(tmp_path: Path):
    ensure_openpi_value_path()
    from openpi_value.shared import normalize as rise_normalize
    from openpi_value.shared.normalize import NormStats

    path_stats = {
        "state": NormStats(
            mean=np.zeros(4, dtype=np.float32),
            std=np.ones(4, dtype=np.float32),
            q01=np.full(4, 0.5, dtype=np.float32),
            q99=np.ones(4, dtype=np.float32),
        ),
        "actions": NormStats(
            mean=np.zeros(4, dtype=np.float32),
            std=np.ones(4, dtype=np.float32),
            q01=np.zeros(4, dtype=np.float32),
            q99=np.ones(4, dtype=np.float32),
        ),
    }
    rise_normalize.save(tmp_path, path_stats)

    cfg = RiseValueConfig(norm_stats_path=str(tmp_path), action_dim=4)
    dataset_stats = _make_lerobot_dataset_stats(2)
    resolved = resolve_rise_norm_stats(cfg, dataset_stats)
    assert resolved is not None
    assert "state" in resolved
    np.testing.assert_allclose(resolved["state"].q01, 0.5)


def test_resolve_rise_norm_stats_falls_back_to_dataset_stats():
    cfg = RiseValueConfig(action_dim=4)
    dataset_stats = _make_lerobot_dataset_stats(2)
    resolved = resolve_rise_norm_stats(cfg, dataset_stats)
    assert resolved is not None
    assert resolved["actions"].q99.shape == (4,)


def test_resolve_rise_norm_stats_returns_none_without_sources():
    cfg = RiseValueConfig(action_dim=4)
    assert resolve_rise_norm_stats(cfg, None) is None


def test_build_rise_pi05_full_prompt_pads_state_to_max_dim():
    state = np.linspace(-1.0, 1.0, 14, dtype=np.float32)
    prompt = build_rise_pi05_full_prompt("pick_up_sock", state, max_state_dim=32)
    assert prompt.startswith("Task: pick up sock, State:")
    assert prompt.endswith(";\nAction: ")
    state_part = prompt.split("State: ", 1)[1].rsplit(";\nAction:", 1)[0]
    assert len(state_part.split()) == 32


def test_select_state_for_rise_prompt_uses_first_timestep():
    state = np.stack([np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32)])
    selected = select_state_for_rise_prompt(state, time_index=0)
    np.testing.assert_allclose(selected, np.ones(4, dtype=np.float32))


def test_inspect_rise_prompt_tokenization_reports_truncation():
    class _FakeSpTokenizer:
        def encode(self, _prompt, add_bos=True):
            del add_bos
            return list(range(205))

    class _FakePaligemmaTokenizer:
        def __init__(self, max_len: int):
            self._max_len = max_len
            self._tokenizer = _FakeSpTokenizer()

        def tokenize(self, prompt, state=None, action_advantage=None):
            del prompt, action_advantage
            full_prompt = build_rise_pi05_full_prompt("task", state, max_state_dim=32)
            tokens = self._tokenizer.encode(full_prompt, add_bos=True)
            raw_len = len(tokens)
            if raw_len < self._max_len:
                padding = [False] * (self._max_len - raw_len)
                mask = [True] * raw_len + padding
                tokens = tokens + padding
            else:
                tokens = tokens[: self._max_len]
                mask = [True] * self._max_len
            return np.asarray(tokens), np.asarray(mask)

    state = np.zeros(32, dtype=np.float32)
    ensure_openpi_value_path()
    with patch("openpi_value.models.tokenizer.PaligemmaTokenizer", _FakePaligemmaTokenizer):
        info = inspect_rise_prompt_tokenization(
            "task",
            state,
            max_state_dim=32,
            tokenizer_max_length=200,
            include_state_in_prompt=True,
        )

    assert info.raw_token_len == 205
    assert info.final_token_len == 200
    assert info.was_truncated is True
    assert info.was_padded is False
    assert "Task: task, State:" in info.full_prompt


def test_tokenize_rise_prompt_task_only():
    class _FakePaligemmaTokenizer:
        def __init__(self, max_len: int):
            self._max_len = max_len

        def tokenize(self, prompt, state=None, action_advantage=None):
            del action_advantage
            assert state is None
            cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
            tokens = [1, 2, 3]
            mask = [True] * len(tokens)
            if len(tokens) < self._max_len:
                pad = self._max_len - len(tokens)
                tokens = tokens + [0] * pad
                mask = mask + [False] * pad
            return np.asarray(tokens), np.asarray(mask)

    ensure_openpi_value_path()
    with patch("openpi_value.models.tokenizer.PaligemmaTokenizer", _FakePaligemmaTokenizer):
        info = inspect_rise_prompt_tokenization(
            "pick_sock",
            None,
            max_state_dim=32,
            tokenizer_max_length=10,
            include_state_in_prompt=False,
        )

    assert info.full_prompt == build_rise_task_only_prompt("pick_sock")
    assert "State:" not in info.full_prompt
    assert info.final_token_len == 3


def test_rise_prepare_prompt_step_respects_include_state_flag():
    class _FakePaligemmaTokenizer:
        def __init__(self, max_len: int):
            self._max_len = max_len
            self._tokenizer = self

        def encode(self, _prompt, add_bos=True):
            del add_bos
            return [0]

    ensure_openpi_value_path()
    with patch("openpi_value.models.tokenizer.PaligemmaTokenizer", _FakePaligemmaTokenizer):
        step_with_state = RisePreparePromptProcessorStep(
            task_key="task",
            state_feature=OBS_STATE,
            max_state_dim=4,
            tokenizer_max_length=200,
            include_state_in_prompt=True,
        )
        step_task_only = RisePreparePromptProcessorStep(
            task_key="task",
            state_feature=OBS_STATE,
            max_state_dim=4,
            tokenizer_max_length=200,
            include_state_in_prompt=False,
        )

        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: torch.zeros(4, dtype=torch.float32)},
            TransitionKey.ACTION: None,
            TransitionKey.REWARD: 0.0,
            TransitionKey.DONE: False,
            TransitionKey.TRUNCATED: False,
            TransitionKey.INFO: {},
            TransitionKey.COMPLEMENTARY_DATA: {"task": "fold_box"},
        }
        out_state = step_with_state(transition)
        out_task = step_task_only(transition)

    assert "Task: fold box, State:" in build_rise_pi05_full_prompt(
        "fold_box", np.zeros(4, dtype=np.float32), max_state_dim=4
    )
    assert build_rise_task_only_prompt("fold_box") == "fold box"
    assert RISE_TOKENIZED_PROMPT_KEY in out_state[TransitionKey.OBSERVATION]
    assert RISE_TOKENIZED_PROMPT_KEY in out_task[TransitionKey.OBSERVATION]


def test_make_rise_pre_post_processors_passes_include_state_flag():
    cfg = RiseValueConfig(include_state_in_prompt=False, device="cpu")
    dataset_stats = _make_lerobot_dataset_stats(2)
    preprocessor, _ = make_rise_pre_post_processors(cfg, dataset_stats=dataset_stats)
    prompt_step = next(
        step for step in preprocessor.steps if isinstance(step, RisePreparePromptProcessorStep)
    )
    assert prompt_step.include_state_in_prompt is False


def test_normalize_hf_repo_id():
    assert _normalize_hf_repo_id("pi05_base") == "lerobot/pi05_base"
    assert _normalize_hf_repo_id("lerobot/pi05_base") == "lerobot/pi05_base"


def test_is_rise_value_checkpoint(tmp_path: Path):
    rise_dir = tmp_path / "rise_ckpt"
    rise_dir.mkdir()
    (rise_dir / "config.json").write_text(json.dumps({"type": "rise"}))
    assert is_rise_value_checkpoint(rise_dir) is True

    pi05_dir = tmp_path / "pi05_ckpt"
    pi05_dir.mkdir()
    (pi05_dir / "config.json").write_text(json.dumps({"type": "pi05"}))
    assert is_rise_value_checkpoint(pi05_dir) is False


def test_resolve_rise_checkpoint_local_dir(tmp_path: Path):
    ckpt_dir = tmp_path / "local_ckpt"
    ckpt_dir.mkdir()
    model_path = ckpt_dir / "model.safetensors"
    model_path.write_bytes(b"")
    resolved_model, resolved_target = _resolve_rise_checkpoint_files(ckpt_dir)
    assert resolved_model == model_path
    assert resolved_target is None


def test_make_rise_pre_post_processors_builds_quantile_step():
    dataset_stats = _make_lerobot_dataset_stats(4)
    cfg = RiseValueConfig(device="cpu", value_TD_learning=False)

    preprocessor, _ = make_rise_pre_post_processors(cfg, dataset_stats=dataset_stats)

    norm_steps = [s for s in preprocessor.steps if isinstance(s, RiseQuantileNormalizeProcessorStep)]
    assert len(norm_steps) == 1
    step = norm_steps[0]
    assert step.norm_stats is not None
    assert step.state_feature == cfg.state_feature
    assert step.action_key == cfg.action_key
    assert step.max_state_dim == cfg.action_dim


def test_rise_policy_from_pretrained_skips_target_when_td_disabled(tmp_path: Path):
    ckpt_dir = tmp_path / "rise_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({"type": "rise", "device": "cpu", "value_TD_learning": True})
    )
    (ckpt_dir / "model.safetensors").write_bytes(b"")
    (ckpt_dir / "target_model.safetensors").write_bytes(b"")

    class _Pi0WithoutTarget:
        TD_learning = False

        def load_state_dict(self, *args, **kwargs):
            return None

    mock_pi0 = _Pi0WithoutTarget()
    init_target = MagicMock()

    with patch("lerobot.values.rise.modeling_rise.ensure_openpi_value_path"):
        import sys
        import types

        pi0_module = types.ModuleType("openpi_value.models_pytorch.pi0_pytorch")
        pi0_module.PI0Pytorch = MagicMock(return_value=mock_pi0)
        mock_pi0.init_target_model = init_target
        with patch.dict(sys.modules, {"openpi_value.models_pytorch.pi0_pytorch": pi0_module}):
            with patch("lerobot.values.rise.modeling_rise.safetensors.torch.load_model") as load_model:
                cfg = RiseValueConfig(device="cpu", value_TD_learning=False)
                policy = RiseValuePolicy.from_pretrained(ckpt_dir, config=cfg)

    init_target.assert_not_called()
    load_model.assert_called_once()  # main weights only, not target
    assert getattr(policy.pi0, "target_model", None) is None
    assert policy._td_learning is False


def test_rise_policy_from_pretrained_loads_config_with_type_field(tmp_path: Path):
    from unittest.mock import MagicMock, patch

    ckpt_dir = tmp_path / "rise_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps({"type": "rise", "device": "cpu"}))
    (ckpt_dir / "model.safetensors").write_bytes(b"")

    mock_pi0 = MagicMock(TD_learning=False, target_model=None)

    with patch("lerobot.values.rise.modeling_rise.ensure_openpi_value_path"):
        import sys
        import types

        pi0_module = types.ModuleType("openpi_value.models_pytorch.pi0_pytorch")
        pi0_module.PI0Pytorch = MagicMock(return_value=mock_pi0)
        with patch.dict(sys.modules, {"openpi_value.models_pytorch.pi0_pytorch": pi0_module}):
            with patch("lerobot.values.rise.modeling_rise.safetensors.torch.load_model"):
                policy = RiseValuePolicy.from_pretrained(ckpt_dir)
    assert isinstance(policy.config, RiseValueConfig)
    assert policy.config.type == "rise"


def test_from_pretrained_downloads_from_hub(tmp_path: Path):
    from huggingface_hub.errors import HfHubHTTPError

    model_path = tmp_path / "model.safetensors"
    model_path.write_bytes(b"")

    mock_pi0 = MagicMock(TD_learning=False, target_model=None)

    def _hf_download(repo_id, filename, **kwargs):
        if filename == "model.safetensors":
            return str(model_path)
        raise HfHubHTTPError("missing")

    with patch("lerobot.values.rise.modeling_rise.ensure_openpi_value_path"):
        import sys
        import types

        pi0_module = types.ModuleType("openpi_value.models_pytorch.pi0_pytorch")
        pi0_module.PI0Pytorch = MagicMock(return_value=mock_pi0)
        with patch.dict(sys.modules, {"openpi_value.models_pytorch.pi0_pytorch": pi0_module}):
            with patch("lerobot.values.rise.modeling_rise.hf_hub_download", side_effect=_hf_download):
                with patch("lerobot.values.rise.modeling_rise.safetensors.torch.load_model") as load_model:
                    cfg = RiseValueConfig(device="cpu", value_TD_learning=False)
                    RiseValuePolicy.from_pretrained("lerobot/pi05_base", config=cfg)
                    load_model.assert_called_once()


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


def test_rise_config_freeze_vlm_backbone_alias():
    cfg = RiseValueConfig(device="cpu", freeze_vlm_backbone=True)
    assert cfg.freeze_vision_encoder is True
    assert cfg.freeze_language_model is True


def test_rise_config_to_pi0_config_passes_freeze_flags():
    cfg = RiseValueConfig(
        device="cpu",
        freeze_vision_encoder=True,
        freeze_language_model=False,
    )
    pi0_cfg = cfg.to_pi0_config()
    assert pi0_cfg.freeze_vision_encoder is True
    assert pi0_cfg.freeze_language_model is False


def _encoder_requires_grad(model, encoder_name: str) -> bool:
    paligemma = model.paligemma_with_expert.paligemma
    encoder = getattr(paligemma, encoder_name)
    return any(param.requires_grad for param in encoder.parameters())


@pytest.fixture
def rise_pi0_factory():
    ensure_openpi_value_path()
    from openpi_value.models_pytorch.pi0_pytorch import PI0Pytorch

    def _build(**config_kwargs):
        config = RiseValueConfig(device="cpu", dtype="float32", **config_kwargs).to_pi0_config()
        model = PI0Pytorch.__new__(PI0Pytorch)
        torch.nn.Module.__init__(model)
        model.config = config
        model.freeze_vision_encoder = getattr(config, "freeze_vision_encoder", False)
        model.freeze_language_model = getattr(config, "freeze_language_model", False)
        if getattr(config, "freeze_vlm_backbone", False):
            model.freeze_vision_encoder = True
            model.freeze_language_model = True
        model.paligemma_with_expert = SimpleNamespace(
            paligemma=SimpleNamespace(
                vision_tower=torch.nn.Linear(4, 4),
                language_model=torch.nn.Linear(4, 4),
            ),
            gemma_expert=torch.nn.Linear(4, 4),
        )
        model._apply_encoder_freeze()
        return model

    return _build


def test_rise_pi0_freeze_vision_encoder(rise_pi0_factory):
    model = rise_pi0_factory(freeze_vision_encoder=True, freeze_language_model=False)
    assert not _encoder_requires_grad(model, "vision_tower")
    assert _encoder_requires_grad(model, "language_model")
    assert any(param.requires_grad for param in model.paligemma_with_expert.gemma_expert.parameters())


def test_rise_pi0_freeze_language_model(rise_pi0_factory):
    model = rise_pi0_factory(freeze_vision_encoder=False, freeze_language_model=True)
    assert _encoder_requires_grad(model, "vision_tower")
    assert not _encoder_requires_grad(model, "language_model")


def test_rise_pi0_freeze_vlm_backbone_alias(rise_pi0_factory):
    model = rise_pi0_factory(freeze_vlm_backbone=True)
    assert not _encoder_requires_grad(model, "vision_tower")
    assert not _encoder_requires_grad(model, "language_model")


def test_rise_pi0_train_keeps_frozen_encoders_in_eval(rise_pi0_factory):
    model = rise_pi0_factory(freeze_vision_encoder=True, freeze_language_model=True)
    model.train(True)
    assert not model.paligemma_with_expert.paligemma.vision_tower.training
    assert not model.paligemma_with_expert.paligemma.language_model.training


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
    dataset.__len__.return_value = 1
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


def test_rise_training_hook_accepts_trajectory_typed_wrapper(rise_policy):
    """TrajectoryTypedDataset has base_dataset but no hf_dataset; hook must still build."""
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

    dataset = MagicMock(spec=["base_dataset", "meta", "__len__"])
    dataset.base_dataset = MagicMock()
    dataset.__len__.return_value = 3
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
    dataset.__len__.return_value = 1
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
    dataset.__len__.return_value = 1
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


def test_rise_policy_defers_td_when_td_start_step_positive():
    mock_pi0 = MagicMock(TD_learning=True, target_model=None, p_with_progress_loss=0.5)
    with patch("lerobot.values.rise.modeling_rise.ensure_openpi_value_path"):
        import sys
        import types

        pi0_module = types.ModuleType("openpi_value.models_pytorch.pi0_pytorch")
        pi0_module.PI0Pytorch = MagicMock(return_value=mock_pi0)
        with patch.dict(sys.modules, {"openpi_value.models_pytorch.pi0_pytorch": pi0_module}):
            policy = RiseValuePolicy(
                RiseValueConfig(device="cpu", value_TD_learning=True, td_start_step=1000)
            )
            policy.pi0 = mock_pi0

    assert policy._td_learning is False
    assert mock_pi0.TD_learning is False


def test_rise_policy_set_td_learning_active_enables_td(rise_policy):
    policy = rise_policy
    mock_pi0 = policy.pi0
    mock_pi0.TD_learning = False
    mock_pi0.target_model = None
    mock_pi0.p_with_progress_loss = 0.5
    policy._td_learning = False
    policy._config_p_with_progress_loss = 0.5

    active = policy.set_td_learning_active(True)

    assert active is True
    assert policy._td_learning is True
    assert mock_pi0.TD_learning is True
    assert mock_pi0.p_with_progress_loss == 0.5
    mock_pi0.init_target_model.assert_called_once()


def test_rise_policy_set_td_learning_active_disable_forces_progress(rise_policy):
    policy = rise_policy
    mock_pi0 = policy.pi0
    policy._td_learning = True
    mock_pi0.TD_learning = True
    mock_pi0.p_with_progress_loss = 0.5

    active = policy.set_td_learning_active(False)

    assert active is False
    assert policy._td_learning is False
    assert mock_pi0.TD_learning is False
    assert mock_pi0.p_with_progress_loss == 1.0


def test_rise_policy_set_td_learning_active_respects_disabled_config(rise_policy):
    policy = rise_policy
    policy.config.value_TD_learning = False
    policy._td_learning = False
    mock_pi0 = policy.pi0
    mock_pi0.TD_learning = False

    active = policy.set_td_learning_active(True)

    assert active is False
    assert policy._td_learning is False
    mock_pi0.init_target_model.assert_not_called()


def test_rise_config_rejects_negative_td_start_step():
    with pytest.raises(ValueError, match="td_start_step"):
        RiseValueConfig(device="cpu", td_start_step=-1)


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
