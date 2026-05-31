#!/usr/bin/env python

from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from lerobot.configs.policies import PreTrainedConfig
from lerobot.scripts import value_infer_viz
from lerobot.datasets.trajectory_type import (
    TRAJECTORY_AUTONOMOUS,
    TRAJECTORY_EXPERT,
    TRAJECTORY_INTERVENTION,
)
from lerobot.scripts.lerobot_value_rise_viz import (
    _AccelerateSamplerLengthDataset,
    apply_rise_viz_value_cli_overrides,
    compute_progress_targets,
    compute_rise_action_advantage_v1,
    compute_rise_action_advantages_for_dataset,
)
from lerobot.utils.checkpoint_utils import resolve_pretrained_model_dir
from lerobot.values.rise.configuration_rise import RiseValueConfig  # noqa: F401 - register subclass
from lerobot.utils.constants import CHECKPOINTS_DIR, LAST_CHECKPOINT_LINK, PRETRAINED_MODEL_DIR


class _FakeHFDataset:
    def __init__(self, data: dict[str, list]):
        self._data = data
        self.column_names = list(data.keys())

    def with_format(self, _):
        return self

    def __len__(self):
        return len(next(iter(self._data.values())))

    def __getitem__(self, key: str | int):
        if isinstance(key, int):
            return {column: values[key] for column, values in self._data.items()}
        return self._data[key]


class _FakeMeta:
    camera_keys = ["observation.images.front"]
    video_keys = []
    total_episodes = 1

    def get_video_file_path(self, ep_idx: int, vid_key: str) -> str:
        return f"videos/{vid_key}/episode-{ep_idx:06d}.mp4"


class _FakeDataset:
    repo_id = "dummy/repo"
    root = "/tmp"
    fps = 30
    episodes = [0]
    meta = _FakeMeta()
    episode_trajectory_types = {0: "expert"}

    def __init__(self):
        self.hf_dataset = _FakeHFDataset(
            {
                "index": [0, 1, 2],
                "episode_index": [0, 0, 0],
                "frame_index": [0, 1, 2],
                "complementary_info.value": [0.1, 0.5, 0.9],
                "complementary_info.advantage": [0.0, 0.0, 0.0],
                "complementary_info.acp_indicator": [0, 0, 0],
                "observation.images.front": [
                    np.zeros((64, 64, 3), dtype=np.uint8),
                    np.zeros((64, 64, 3), dtype=np.uint8),
                    np.zeros((64, 64, 3), dtype=np.uint8),
                ],
            }
        )


def test_compute_progress_targets_clips_positive():
    progress = np.array([0.0, 5.0, 10.0], dtype=np.float32)
    length = np.array([10.0, 10.0, 10.0], dtype=np.float32)
    targets = compute_progress_targets(progress, length, exist_negative_progress=False)
    np.testing.assert_allclose(targets, [0.0, 0.5, 1.0], rtol=1e-5)


def test_compute_rise_action_advantage_v1_simple():
    values = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    advantages = compute_rise_action_advantage_v1(values, chunk_size=50)
    np.testing.assert_allclose(advantages, [0.75, 0.5, 0.0], rtol=1e-5)


def test_compute_rise_action_advantage_v1_partial_horizon():
    values = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    advantages = compute_rise_action_advantage_v1(values, chunk_size=2)
    np.testing.assert_allclose(advantages, [0.75, 0.5, 0.0], rtol=1e-5)


def test_compute_rise_action_advantages_for_dataset_two_episodes():
    full_values = np.array([0.0, 1.0, 0.0, 0.5], dtype=np.float32)
    episode_indices = np.array([0, 0, 1, 1], dtype=np.int64)
    frame_indices = np.array([0, 1, 0, 1], dtype=np.int64)
    advantages = compute_rise_action_advantages_for_dataset(
        full_values, episode_indices, frame_indices, chunk_size=50
    )
    np.testing.assert_allclose(advantages, [1.0, 0.0, 0.5, 0.0], rtol=1e-5)


def test_compute_rise_action_advantage_v1_skips_nan():
    values = np.array([0.0, np.nan, 1.0], dtype=np.float32)
    advantages = compute_rise_action_advantage_v1(values, chunk_size=50)
    np.testing.assert_allclose(advantages, [0.0, 0.0, 0.0], rtol=1e-5)


def test_compute_progress_targets_allows_negative():
    progress = np.array([-5.0, 0.0, 5.0], dtype=np.float32)
    length = np.array([10.0, 10.0, 10.0], dtype=np.float32)
    targets = compute_progress_targets(progress, length, exist_negative_progress=True)
    np.testing.assert_allclose(targets, [-0.5, 0.0, 0.5], rtol=1e-5)


def test_pretrained_config_loads_rise_with_type_field(tmp_path: Path):
    model_dir = tmp_path / "pretrained_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"type": "rise"}')

    cfg = PreTrainedConfig.from_pretrained(model_dir)
    assert isinstance(cfg, RiseValueConfig)
    assert cfg.type == "rise"


def test_resolve_pretrained_model_dir_direct(tmp_path: Path):
    model_dir = tmp_path / "pretrained_model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"")
    (model_dir / "config.json").write_text('{"type": "rise"}')

    resolved = resolve_pretrained_model_dir(model_dir, "last")
    assert resolved == model_dir


def test_resolve_pretrained_model_dir_training_output(tmp_path: Path):
    output_dir = tmp_path / "run"
    step_dir = output_dir / CHECKPOINTS_DIR / "000050" / PRETRAINED_MODEL_DIR
    step_dir.mkdir(parents=True)
    (step_dir / "model.safetensors").write_bytes(b"")
    (step_dir / "config.json").write_text('{"type": "rise"}')
    (output_dir / CHECKPOINTS_DIR / LAST_CHECKPOINT_LINK).symlink_to("000050")

    resolved = resolve_pretrained_model_dir(output_dir, "last")
    assert resolved.resolve() == step_dir.resolve()


def test_resolve_infer_episodes_full_when_all_and_no_num():
    pool = list(range(20))
    assert value_infer_viz._resolve_infer_episodes(
        available_episodes=pool,
        viz_episodes="all",
        viz_num=None,
        seed=42,
        total_episodes=20,
    ) is None


def test_resolve_infer_episodes_explicit_list():
    pool = list(range(10))
    resolved = value_infer_viz._resolve_infer_episodes(
        available_episodes=pool,
        viz_episodes="0,1,2",
        viz_num=None,
        seed=42,
        total_episodes=10,
    )
    assert resolved == [0, 1, 2]


def test_resolve_infer_episodes_all_with_num():
    pool = list(range(20))
    resolved = value_infer_viz._resolve_infer_episodes(
        available_episodes=pool,
        viz_episodes="all",
        viz_num=5,
        seed=42,
        total_episodes=20,
    )
    assert resolved is not None
    assert len(resolved) == 5


def test_resolve_viz_episodes_fixed_episodes_skips_resample():
    pool = list(range(20))
    fixed = [3, 7, 11]
    resolved = value_infer_viz._resolve_viz_episodes(
        available_episodes=pool,
        viz_episodes="all",
        viz_num=5,
        seed=99,
        total_episodes=20,
        fixed_episodes=fixed,
    )
    assert resolved == fixed


def test_resolve_viz_episodes_random_sample():
    pool = list(range(20))
    first = value_infer_viz._resolve_viz_episodes(
        available_episodes=pool,
        viz_episodes="all",
        viz_num=5,
        seed=42,
        total_episodes=20,
    )
    second = value_infer_viz._resolve_viz_episodes(
        available_episodes=pool,
        viz_episodes="all",
        viz_num=5,
        seed=42,
        total_episodes=20,
    )
    assert len(first) == 5
    assert first == second
    assert all(ep in pool for ep in first)


def test_resolve_viz_episodes_subset_then_sample():
    pool = list(range(10))
    selected = value_infer_viz._resolve_viz_episodes(
        available_episodes=pool,
        viz_episodes="0,1,2,3,4",
        viz_num=2,
        seed=7,
        total_episodes=10,
    )
    assert len(selected) == 2
    assert all(ep in {0, 1, 2, 3, 4} for ep in selected)


def test_resolve_viz_episodes_stratified_per_type():
    episode_trajectory_types = {
        0: TRAJECTORY_EXPERT,
        1: TRAJECTORY_EXPERT,
        2: TRAJECTORY_EXPERT,
        10: TRAJECTORY_AUTONOMOUS,
        11: TRAJECTORY_AUTONOMOUS,
        20: TRAJECTORY_INTERVENTION,
        21: TRAJECTORY_INTERVENTION,
        22: TRAJECTORY_INTERVENTION,
    }
    available = list(episode_trajectory_types.keys())
    selected = value_infer_viz._resolve_viz_episodes(
        available_episodes=available,
        viz_episodes="all",
        viz_num=2,
        seed=42,
        total_episodes=30,
        episode_trajectory_types=episode_trajectory_types,
        stratified_by_trajectory_type=True,
    )
    assert len(selected) == 6
    type_counts = {
        TRAJECTORY_EXPERT: 0,
        TRAJECTORY_AUTONOMOUS: 0,
        TRAJECTORY_INTERVENTION: 0,
    }
    for ep in selected:
        type_counts[episode_trajectory_types[ep]] += 1
    assert type_counts[TRAJECTORY_EXPERT] == 2
    assert type_counts[TRAJECTORY_AUTONOMOUS] == 2
    assert type_counts[TRAJECTORY_INTERVENTION] == 2


def test_resolve_viz_episodes_stratified_respects_available_filter():
    episode_trajectory_types = {
        0: TRAJECTORY_EXPERT,
        1: TRAJECTORY_EXPERT,
        10: TRAJECTORY_AUTONOMOUS,
        11: TRAJECTORY_AUTONOMOUS,
        20: TRAJECTORY_INTERVENTION,
        21: TRAJECTORY_INTERVENTION,
    }
    available = [0, 1, 10, 11]
    selected = value_infer_viz._resolve_viz_episodes(
        available_episodes=available,
        viz_episodes="all",
        viz_num=2,
        seed=7,
        total_episodes=30,
        episode_trajectory_types=episode_trajectory_types,
        stratified_by_trajectory_type=True,
    )
    assert len(selected) == 4
    assert all(ep in available for ep in selected)
    assert 20 not in selected
    assert 21 not in selected


def test_draw_overlay_shows_advantage_when_enabled():
    frame = Image.new("RGB", (128, 128), color=(30, 30, 30))
    values = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    advantages = np.linspace(0.0, 0.5, 8, dtype=np.float32)
    with_advantage = value_infer_viz._draw_overlay(
        frame=frame,
        values=values,
        current_step=5,
        advantage_t=float(advantages[5]),
        acp_t=0,
        highlight_current_point=False,
        y_min=-0.1,
        y_max=1.1,
        advantages=advantages,
        show_indicator=False,
        show_advantage=True,
    )
    without_advantage = value_infer_viz._draw_overlay(
        frame=frame,
        values=values,
        current_step=5,
        advantage_t=float(advantages[5]),
        acp_t=0,
        highlight_current_point=False,
        y_min=-0.1,
        y_max=1.1,
        show_indicator=False,
        show_advantage=False,
    )
    diff = np.asarray(with_advantage, dtype=np.int16) - np.asarray(without_advantage, dtype=np.int16)
    assert int(np.sum(np.abs(diff))) > 0


def test_draw_overlay_hides_indicator_when_disabled():
    frame = Image.new("RGB", (128, 128), color=(30, 30, 30))
    values = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    indicators = np.array([0, 0, 0, 1, 1, 1, 0, 0], dtype=np.int64)
    with_indicator = value_infer_viz._draw_overlay(
        frame=frame,
        values=values,
        current_step=5,
        advantage_t=0.0,
        acp_t=1,
        highlight_current_point=True,
        y_min=-1.0,
        y_max=1.0,
        indicators=indicators,
        show_indicator=True,
    )
    without_indicator = value_infer_viz._draw_overlay(
        frame=frame,
        values=values,
        current_step=5,
        advantage_t=0.0,
        acp_t=1,
        highlight_current_point=True,
        y_min=-1.0,
        y_max=1.0,
        indicators=indicators,
        show_indicator=False,
    )
    diff = np.asarray(with_indicator, dtype=np.int16) - np.asarray(without_indicator, dtype=np.int16)
    assert int(np.sum(np.abs(diff))) > 0


def test_draw_overlay_shows_trajectory_type():
    frame = Image.new("RGB", (128, 128), color=(30, 30, 30))
    values = np.linspace(-0.5, 0.8, 8, dtype=np.float32)
    without = value_infer_viz._draw_overlay(
        frame=frame,
        values=values,
        current_step=3,
        advantage_t=0.0,
        acp_t=0,
        highlight_current_point=False,
        y_min=-1.0,
        y_max=1.0,
    )
    with_traj = value_infer_viz._draw_overlay(
        frame=frame,
        values=values,
        current_step=3,
        advantage_t=0.0,
        acp_t=0,
        highlight_current_point=False,
        y_min=-1.0,
        y_max=1.0,
        trajectory_type="expert",
    )
    assert without.size == with_traj.size
    diff = np.asarray(without, dtype=np.int16) - np.asarray(with_traj, dtype=np.int16)
    assert int(np.sum(np.abs(diff))) > 0


def test_accelerate_sampler_length_dataset_sets_total_dataset_length():
    dataset = _FakeDataset()
    wrapped = _AccelerateSamplerLengthDataset(dataset, num_samples=42)
    assert wrapped.total_dataset_length == 42
    assert wrapped.hf_dataset is dataset.hf_dataset
    assert wrapped.repo_id == dataset.repo_id


def test_resolve_pretrained_model_dir_missing_raises(tmp_path: Path):
    try:
        resolve_pretrained_model_dir(tmp_path / "missing", "last")
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


def test_apply_rise_viz_value_cli_overrides_keeps_checkpoint_without_cli():
    value_cfg = RiseValueConfig(include_state_in_prompt=True)
    cli_value = RiseValueConfig(include_state_in_prompt=False)

    with patch(
        "lerobot.scripts.lerobot_value_rise_viz._rise_include_state_in_prompt_cli_specified",
        return_value=False,
    ):
        logs = apply_rise_viz_value_cli_overrides(value_cfg, cli_value)

    assert value_cfg.include_state_in_prompt is True
    assert any("from checkpoint" in line for line in logs)


def test_apply_rise_viz_value_cli_overrides_include_state_from_cli():
    value_cfg = RiseValueConfig(include_state_in_prompt=True)
    cli_value = RiseValueConfig(include_state_in_prompt=False, norm_stats_path="/tmp/norms")

    with patch(
        "lerobot.scripts.lerobot_value_rise_viz._rise_include_state_in_prompt_cli_specified",
        return_value=True,
    ):
        logs = apply_rise_viz_value_cli_overrides(value_cfg, cli_value)

    assert value_cfg.include_state_in_prompt is False
    assert value_cfg.norm_stats_path == "/tmp/norms"
    assert any("CLI override" in line for line in logs)


def test_rise_include_state_in_prompt_cli_specified_detects_argv():
    from lerobot.scripts.lerobot_value_rise_viz import _rise_include_state_in_prompt_cli_specified

    with patch("sys.argv", ["prog", "--value.no-include_state_in_prompt"]):
        assert _rise_include_state_in_prompt_cli_specified() is True

    with patch("lerobot.scripts.lerobot_value_rise_viz.parse_arg", return_value="false"):
        assert _rise_include_state_in_prompt_cli_specified() is True

    with patch("sys.argv", ["prog"]), patch(
        "lerobot.scripts.lerobot_value_rise_viz.parse_arg", return_value=None
    ):
        assert _rise_include_state_in_prompt_cli_specified() is False


def test_export_overlay_videos_from_image_frames(tmp_path: Path):
    dataset = _FakeDataset()
    written = value_infer_viz._export_overlay_videos(
        dataset=dataset,
        value_field="complementary_info.value",
        advantage_field="complementary_info.advantage",
        indicator_field="complementary_info.acp_indicator",
        viz_episodes="all",
        video_key="observation.images.front",
        video_keys=None,
        output_dir=tmp_path,
        overwrite=True,
        vcodec="libsvtav1",
        episode_trajectory_types=dataset.episode_trajectory_types,
    )
    assert len(written) == 1
    assert written[0].exists()
    assert written[0].suffix == ".mp4"
