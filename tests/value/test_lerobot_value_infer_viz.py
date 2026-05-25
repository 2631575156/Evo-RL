#!/usr/bin/env python

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lerobot.configs.value import (
    ValueInferenceACPConfig,
    ValueInferenceCheckpointConfig,
    ValueInferenceDatasetConfig,
    ValueInferencePipelineConfig,
    ValueInferenceVizConfig,
)
from lerobot.scripts import lerobot_value_infer as value_infer, value_infer_viz


class _FakeHFDataset:
    def __init__(self, data: dict[str, list]):
        self._data = data
        self.column_names = list(data.keys())

    def with_format(self, _):
        return self

    def __len__(self):
        return len(next(iter(self._data.values())))

    def __getitem__(self, key: str):
        return self._data[key]


class _FakeAccelerator:
    def __init__(self):
        self.is_main_process = True
        self.num_processes = 1
        self.device = torch.device("cpu")

    def wait_for_everyone(self):
        return None

    def end_training(self):
        return None


class _FakeMeta:
    camera_keys = ["observation.images.front"]
    video_keys = ["observation.images.front"]

    def get_video_file_path(self, ep_idx: int, vid_key: str) -> str:
        return f"videos/{vid_key}/episode-{ep_idx:06d}.mp4"


class _FakeDataset:
    repo_id = "dummy/repo"
    root = "/tmp"
    fps = 30
    episodes = [64, 101]
    meta = _FakeMeta()

    def __init__(self):
        self.hf_dataset = _FakeHFDataset(
            {
                "index": [1000, 1001, 1002, 5000, 5001],
                "episode_index": [64, 64, 64, 101, 101],
                "frame_index": [0, 1, 2, 0, 1],
                "complementary_info.value": [-0.8, -0.7, -0.6, -0.3, -0.2],
                "complementary_info.advantage": [0.1, 0.2, 0.3, 0.4, 0.5],
                "complementary_info.acp_indicator": [0, 1, 1, 0, 1],
            }
        )


def test_select_video_key_prefers_front_when_video_key_not_set():
    keys = [
        "observation.images.left_wrist",
        "observation.images.right_wrist",
        "observation.images.right_front",
    ]
    assert value_infer_viz._select_video_key(keys, None) == "observation.images.right_front"


def test_export_overlay_videos_uses_episode_index_for_subset_alignment(monkeypatch, tmp_path: Path):
    dataset = _FakeDataset()

    def _fake_export_single_episode(
        src,
        dst,
        ep_values,
        ep_advantages,
        ep_indicators,
        episode_timestamps_s,
        fps,
        vcodec,
        tolerance_s,
        video_backend,
        frame_storage_mode,
        temp_dir_root,
        smooth_window=1,
        show_advantages=False,
        show_indicator=False,
    ):
        assert isinstance(src, Path)
        assert isinstance(dst, Path)
        assert isinstance(episode_timestamps_s, np.ndarray)
        assert fps == 30
        assert vcodec == "libsvtav1"
        assert tolerance_s > 0
        assert frame_storage_mode == "memory"
        assert temp_dir_root == tmp_path
        assert isinstance(ep_values, np.ndarray)
        assert isinstance(ep_advantages, np.ndarray)
        assert isinstance(ep_indicators, np.ndarray)
        assert smooth_window == 1
        return dst

    monkeypatch.setattr(value_infer_viz, "_export_single_episode", _fake_export_single_episode)

    written = value_infer_viz._export_overlay_videos(
        dataset=dataset,
        value_field="complementary_info.value",
        advantage_field="complementary_info.advantage",
        indicator_field="complementary_info.acp_indicator",
        viz_episodes="all",
        video_key=None,
        video_keys=None,
        output_dir=tmp_path,
        overwrite=True,
        vcodec="libsvtav1",
    )

    assert len(written) == 2
    names = [path.name for path in written]
    assert any("episode_0064" in name for name in names)
    assert any("episode_0101" in name for name in names)


def test_export_overlay_videos_passes_disk_storage_mode(monkeypatch, tmp_path: Path):
    dataset = _FakeDataset()

    def _fake_export_single_episode(
        src,
        dst,
        ep_values,
        ep_advantages,
        ep_indicators,
        episode_timestamps_s,
        fps,
        vcodec,
        tolerance_s,
        video_backend,
        frame_storage_mode,
        temp_dir_root,
        smooth_window=1,
        show_advantages=False,
        show_indicator=False,
    ):
        assert isinstance(episode_timestamps_s, np.ndarray)
        assert tolerance_s > 0
        assert frame_storage_mode == "disk"
        assert temp_dir_root == tmp_path
        assert smooth_window == 1
        return dst

    monkeypatch.setattr(value_infer_viz, "_export_single_episode", _fake_export_single_episode)

    written = value_infer_viz._export_overlay_videos(
        dataset=dataset,
        value_field="complementary_info.value",
        advantage_field="complementary_info.advantage",
        indicator_field="complementary_info.acp_indicator",
        viz_episodes="all",
        video_key=None,
        video_keys=None,
        output_dir=tmp_path,
        overwrite=True,
        vcodec="h264",
        frame_storage_mode="disk",
    )

    assert len(written) == 2


def test_get_video_encode_options_for_h264_nvenc():
    options, pix_fmt = value_infer_viz._get_video_encode_options("h264_nvenc")
    assert pix_fmt == "yuv420p"
    assert options["preset"] == "p4"
    assert options["rc"] == "vbr"
    assert options["cq"] == "28"
    assert options["b"] == "0"
    assert options["g"] == "60"
    assert "crf" not in options


def test_get_episode_value_bounds_returns_episode_min_max():
    y_min, y_max = value_infer_viz._get_episode_value_bounds(np.array([-0.7, -0.3, -0.5], dtype=np.float32))
    assert np.isclose(y_min, -0.7)
    assert np.isclose(y_max, -0.3)


def test_allocate_chart_bands():
    assert value_infer_viz._allocate_chart_bands(False, False) == {"value": (0.00, 1.00)}
    assert value_infer_viz._allocate_chart_bands(True, False)["advantage"] == (0.65, 0.98)
    assert value_infer_viz._allocate_chart_bands(False, True)["indicator"] == (0.72, 0.98)
    both = value_infer_viz._allocate_chart_bands(True, True)
    assert both["value"] == (0.00, 0.50)
    assert both["advantage"] == (0.52, 0.74)
    assert both["indicator"] == (0.76, 0.98)


def test_get_episode_advantage_bounds_includes_zero():
    y_min, y_max = value_infer_viz._get_episode_advantage_bounds(np.array([0.1, 0.5, 0.3], dtype=np.float32))
    assert y_min <= 0.0
    assert y_max >= 0.5

    y_min, y_max = value_infer_viz._get_episode_advantage_bounds(np.array([-0.4, -0.2], dtype=np.float32))
    assert y_min <= -0.4
    assert y_max >= 0.0


def test_draw_overlay_respects_show_flags(monkeypatch):
    captured_texts: list[str] = []

    class _FakeDraw:
        def __init__(self, *args, **kwargs):
            pass

        def line(self, *args, **kwargs):
            return None

        def ellipse(self, *args, **kwargs):
            return None

        def rectangle(self, *args, **kwargs):
            return None

        def text(self, xy, text, **kwargs):
            captured_texts.append(str(text))

        def textbbox(self, xy, text, **kwargs):
            text = str(text)
            return (0, 0, len(text) * 8, 12)

    monkeypatch.setattr(value_infer_viz.ImageDraw, "Draw", _FakeDraw)

    frame = Image.new("RGB", (640, 480), color=(20, 20, 20))
    values = np.array([-0.5, -0.3], dtype=np.float32)
    advantages = np.array([0.1, -0.2], dtype=np.float32)
    indicators = np.array([0, 1], dtype=np.int64)

    value_infer_viz._draw_overlay(
        frame,
        values,
        1,
        y_min=-0.5,
        y_max=-0.3,
        advantages=advantages,
        indicators=indicators,
        show_advantages=False,
        show_indicator=False,
    )
    assert "value" in captured_texts
    assert "advantage" not in captured_texts
    assert "indicator" not in captured_texts
    assert all("indicator" not in text for text in captured_texts if text.startswith("value "))

    captured_texts.clear()
    value_infer_viz._draw_overlay(
        frame,
        values,
        1,
        y_min=-0.5,
        y_max=-0.3,
        advantages=advantages,
        indicators=indicators,
        show_advantages=True,
        show_indicator=True,
        adv_y_min=-0.2,
        adv_y_max=0.1,
    )
    assert "advantage" in captured_texts
    assert "indicator" in captured_texts
    assert any("advantage" in text for text in captured_texts if "|" in text)
    assert any("indicator" in text for text in captured_texts if "|" in text)


def test_export_overlay_videos_passes_show_flags(monkeypatch, tmp_path: Path):
    dataset = _FakeDataset()
    captured: dict[str, bool] = {}

    def _fake_export_single_episode(
        src,
        dst,
        ep_values,
        ep_advantages,
        ep_indicators,
        episode_timestamps_s,
        fps,
        vcodec,
        tolerance_s,
        video_backend,
        frame_storage_mode,
        temp_dir_root,
        smooth_window=1,
        show_advantages=False,
        show_indicator=False,
    ):
        captured["show_advantages"] = show_advantages
        captured["show_indicator"] = show_indicator
        return dst

    monkeypatch.setattr(value_infer_viz, "_export_single_episode", _fake_export_single_episode)

    value_infer_viz._export_overlay_videos(
        dataset=dataset,
        value_field="complementary_info.value",
        advantage_field="complementary_info.advantage",
        indicator_field="complementary_info.acp_indicator",
        viz_episodes="all",
        video_key=None,
        video_keys=None,
        output_dir=tmp_path,
        overwrite=True,
        vcodec="libsvtav1",
        show_advantages=True,
        show_indicator=True,
    )

    assert captured["show_advantages"] is True
    assert captured["show_indicator"] is True


def test_reuse_existing_value_field_does_not_require_checkpoint_path():
    cfg = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="dummy/repo"),
        inference=ValueInferenceCheckpointConfig(
            checkpoint_path="",
            reuse_existing_value_field=True,
        ),
        acp=ValueInferenceACPConfig(enable=False),
        viz=ValueInferenceVizConfig(enable=False),
    )

    cfg.validate()
    assert cfg.inference.checkpoint_path == ""


def test_reuse_existing_value_field_does_not_require_checkpoint_path():
    cfg = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="dummy/repo"),
        inference=ValueInferenceCheckpointConfig(
            checkpoint_path="",
            reuse_existing_value_field=True,
        ),
        acp=ValueInferenceACPConfig(enable=False),
        viz=ValueInferenceVizConfig(enable=False),
    )

    cfg.validate()
    assert cfg.inference.checkpoint_path == ""
    assert cfg.inference.write_to_dataset is True


def test_viz_enable_defaults_write_to_dataset_false():
    cfg = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="dummy/repo"),
        inference=ValueInferenceCheckpointConfig(checkpoint_path="/tmp/unused"),
        viz=ValueInferenceVizConfig(enable=True),
    )

    cfg.validate()
    assert cfg.inference.write_to_dataset is False


def test_viz_enable_with_explicit_write_to_dataset_true():
    cfg = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="dummy/repo"),
        inference=ValueInferenceCheckpointConfig(
            checkpoint_path="/tmp/unused",
            write_to_dataset=True,
        ),
        viz=ValueInferenceVizConfig(enable=True),
    )

    cfg.validate()
    assert cfg.inference.write_to_dataset is True


def test_resolve_inference_episodes_from_viz_episodes():
    cfg = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="dummy/repo"),
        inference=ValueInferenceCheckpointConfig(checkpoint_path="/tmp/unused"),
        viz=ValueInferenceVizConfig(enable=True, episodes="0,5"),
    )
    cfg.validate()

    resolved = value_infer._resolve_inference_episodes(cfg, total_episodes=20)
    assert resolved == [0, 5]


def test_resolve_inference_episodes_respects_dataset_episodes():
    cfg = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="dummy/repo", episodes=[1, 2]),
        inference=ValueInferenceCheckpointConfig(checkpoint_path="/tmp/unused"),
        viz=ValueInferenceVizConfig(enable=True, episodes="0,5"),
    )
    cfg.validate()

    resolved = value_infer._resolve_inference_episodes(cfg, total_episodes=20)
    assert resolved == [1, 2]


class _FakeInferDataset(_FakeDataset):
    def __init__(self):
        super().__init__()
        self.hf_dataset = _FakeHFDataset(
            {
                "index": [1000, 1001],
                "episode_index": [64, 64],
                "frame_index": [0, 1],
                "task_index": [0, 0],
                "complementary_info.value": [-0.8, -0.7],
                "complementary_info.advantage": [0.1, 0.2],
                "complementary_info.acp_indicator": [0, 1],
            }
        )


class _FakePistar06Config:
    task_index_feature = "task_index"
    bin_min = -1.0
    bin_max = 0.0


class _FakeValuePolicy:
    def eval(self):
        return None

    def predict_value(self, batch):
        size = batch["index"].shape[0] if isinstance(batch["index"], torch.Tensor) else len(batch["index"])
        return torch.full((size,), -0.5, dtype=torch.float32)


class _FakeDataLoader:
    def __init__(self, dataset, **kwargs):
        self._dataset = dataset

    def __len__(self):
        return 1

    def __iter__(self):
        raw = self._dataset.hf_dataset.with_format(None)
        yield {
            "index": torch.tensor(raw["index"], dtype=torch.long),
            "episode_index": torch.tensor(raw["episode_index"], dtype=torch.long),
            "frame_index": torch.tensor(raw["frame_index"], dtype=torch.long),
            "task_index": torch.tensor(raw["task_index"], dtype=torch.long),
        }


class _FakeAcceleratorWithPrepare(_FakeAccelerator):
    def prepare(self, obj):
        return obj

    def gather_for_metrics(self, tensor):
        return tensor

    def unwrap_model(self, model):
        return model

    def autocast(self):
        from contextlib import nullcontext

        return nullcontext()


def _run_viz_readonly_pipeline(monkeypatch, tmp_path: Path, *, write_to_dataset: bool | None):
    accelerator = _FakeAcceleratorWithPrepare()
    dataset = _FakeInferDataset()
    write_calls: list[bool] = []
    export_calls: list[bool] = []

    def _track_write(*args, **kwargs):
        write_calls.append(True)

    def _fake_export_overlay_videos(**kwargs):
        export_calls.append(True)
        return [kwargs["output_dir"] / "dummy.mp4"]

    monkeypatch.setattr(value_infer, "_create_accelerator", lambda cfg, acc: accelerator)
    monkeypatch.setattr(
        value_infer,
        "_init_runtime",
        lambda cfg, accelerator: (tmp_path / "runtime" / "value", torch.device("cpu")),
    )
    monkeypatch.setattr(value_infer, "_apply_inference_episode_resolution", lambda cfg: None)
    monkeypatch.setattr(value_infer, "_load_dataset_distributed", lambda cfg, accelerator: dataset)
    monkeypatch.setattr(value_infer, "_resolve_pretrained_model_dir", lambda **kwargs: tmp_path / "ckpt")
    monkeypatch.setattr(
        value_infer,
        "_load_value_policy_and_processors",
        lambda **kwargs: (_FakeValuePolicy(), _FakePistar06Config(), lambda batch: batch),
    )
    monkeypatch.setattr(value_infer, "DataLoader", _FakeDataLoader)
    monkeypatch.setattr(value_infer, "_write_columns_in_place", _track_write)
    monkeypatch.setattr(value_infer, "_export_overlay_videos", _fake_export_overlay_videos)

    inference_cfg = ValueInferenceCheckpointConfig(
        checkpoint_path=str(tmp_path / "ckpt"),
        write_to_dataset=write_to_dataset,
    )
    cfg = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="dummy/repo"),
        inference=inference_cfg,
        acp=ValueInferenceACPConfig(enable=False),
        viz=ValueInferenceVizConfig(enable=True, episodes="64"),
        output_dir=tmp_path / "pipeline_out",
        job_name="viz_readonly_test",
    )

    return value_infer.run_value_inference_pipeline(cfg), write_calls, export_calls


def test_viz_readonly_skips_write_columns_in_place(monkeypatch, tmp_path: Path):
    result, write_calls, export_calls = _run_viz_readonly_pipeline(
        monkeypatch, tmp_path, write_to_dataset=None
    )

    assert write_calls == []
    assert export_calls == [True]
    assert result["dataset_write_skipped"] is True
    assert result["viz_outputs"] == [str(tmp_path / "runtime" / "value" / "viz" / "dummy.mp4")]


def test_explicit_write_to_dataset_true_calls_write(monkeypatch, tmp_path: Path):
    result, write_calls, export_calls = _run_viz_readonly_pipeline(
        monkeypatch, tmp_path, write_to_dataset=True
    )

    assert write_calls == [True]
    assert export_calls == [True]
    assert result["dataset_write_skipped"] is False


def test_acp_disabled_skips_value_inference_and_uses_default_viz_dir(monkeypatch, tmp_path: Path):
    accelerator = _FakeAccelerator()
    dataset = _FakeDataset()
    captured: dict[str, Path] = {}

    def _fake_export_overlay_videos(**kwargs):
        out_dir = kwargs["output_dir"]
        captured["output_dir"] = out_dir
        return [out_dir / "dummy.mp4"]

    def _fail_resolve_pretrained(*args, **kwargs):
        raise AssertionError("checkpoint resolution should be skipped when acp.enable=false")

    monkeypatch.setattr(value_infer, "_create_accelerator", lambda cfg, acc: accelerator)
    monkeypatch.setattr(
        value_infer,
        "_init_runtime",
        lambda cfg, accelerator: (tmp_path / "runtime" / "value", torch.device("cpu")),
    )
    monkeypatch.setattr(value_infer, "_load_dataset_distributed", lambda cfg, accelerator: dataset)
    monkeypatch.setattr(value_infer, "_resolve_pretrained_model_dir", _fail_resolve_pretrained)
    monkeypatch.setattr(value_infer, "_export_overlay_videos", _fake_export_overlay_videos)

    cfg = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="dummy/repo"),
        inference=ValueInferenceCheckpointConfig(
            checkpoint_path="unused",
            reuse_existing_value_field=True,
        ),
        acp=ValueInferenceACPConfig(enable=False),
        viz=ValueInferenceVizConfig(enable=True, episodes="all"),
        output_dir=tmp_path / "pipeline_out",
        job_name="viz_skip_test",
    )

    result = value_infer.run_value_inference_pipeline(cfg)

    expected_viz_dir = tmp_path / "runtime" / "value" / "viz"
    assert captured["output_dir"] == expected_viz_dir
    assert result["main_process"] is True
    assert result["acp_enabled"] is False
    assert result["value_inference_skipped"] is True
    assert result["checkpoint"] is None
    assert result["viz_outputs"] == [str(expected_viz_dir / "dummy.mp4")]


def test_decode_frames_at_timestamps_scales_float_frames_to_uint8(monkeypatch, tmp_path: Path):
    fake = torch.full((1, 3, 2, 2), 0.5, dtype=torch.float32)

    def _fake_decode_video_frames(video_path, timestamps, tolerance_s, backend):
        return fake

    monkeypatch.setattr(value_infer_viz, "decode_video_frames", _fake_decode_video_frames)
    frames = value_infer_viz._decode_frames_at_timestamps(
        video_file=tmp_path / "dummy.mp4",
        timestamps_s=np.array([0.0], dtype=np.float64),
        tolerance_s=1e-4,
        backend="pyav",
    )

    assert len(frames) == 1
    assert isinstance(frames[0], Image.Image)
    arr = np.asarray(frames[0], dtype=np.uint8)
    assert int(arr.mean()) >= 120
