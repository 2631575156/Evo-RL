#!/usr/bin/env python

import numpy as np
import torch

from lerobot.datasets.trajectory_type import (
    TRAJECTORY_AUTONOMOUS,
    TRAJECTORY_EXPERT,
    TRAJECTORY_INTERVENTION,
)
from lerobot.configs.value_train import ValueTargetsConfig
from lerobot.values.pistar06.modeling_pistar06 import (
    EpisodeTargetInfo,
    _should_use_td_loss,
    build_bin_centers,
    compute_normalized_value_targets,
    compute_progress_value_targets,
    compute_td_loss_weights,
    compute_td_rewards_and_done,
    compute_td_value_targets,
    expected_value_from_logits,
    project_values_to_bins,
)


def test_compute_normalized_value_targets():
    episode_indices = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    frame_indices = np.array([0, 1, 2, 0, 1], dtype=np.int64)
    episode_info = {
        0: EpisodeTargetInfo(episode_index=0, task_index=0, length=3, success=True),
        1: EpisodeTargetInfo(episode_index=1, task_index=0, length=2, success=False),
    }
    task_scales = {0: 3.0}

    targets = compute_normalized_value_targets(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_info=episode_info,
        task_scales=task_scales,
        c_fail_coef=1.0,
    )
    expected_targets = np.array([-2 / 6, -1 / 6, 0.0, -4 / 6, -3 / 6], dtype=np.float32)
    assert np.allclose(targets, expected_targets)


def test_compute_progress_value_targets_expert_only():
    episode_indices = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
    frame_indices = np.array([0, 1, 2, 0, 1, 0], dtype=np.int64)
    episode_lengths = {0: 3, 1: 2, 2: 4}
    episode_trajectory_types = {
        0: TRAJECTORY_EXPERT,
        1: TRAJECTORY_INTERVENTION,
        2: TRAJECTORY_AUTONOMOUS,
    }

    targets, loss_weights = compute_progress_value_targets(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_lengths=episode_lengths,
        episode_trajectory_types=episode_trajectory_types,
    )

    expected_targets = np.array([0.0, 1 / 3, 2 / 3, 0.0, 0.0, 0.0], dtype=np.float32)
    expected_weights = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert np.allclose(targets, expected_targets)
    assert np.allclose(loss_weights, expected_weights)


def test_compute_progress_value_targets_clips_to_range():
    episode_indices = np.array([0, 0], dtype=np.int64)
    frame_indices = np.array([0, 5], dtype=np.int64)
    episode_lengths = {0: 3}
    episode_trajectory_types = {0: TRAJECTORY_EXPERT}

    targets, loss_weights = compute_progress_value_targets(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_lengths=episode_lengths,
        episode_trajectory_types=episode_trajectory_types,
        clip_min=-1.0,
        clip_max=1.0,
    )

    assert np.allclose(targets, np.array([0.0, 1.0], dtype=np.float32))
    assert np.allclose(loss_weights, np.array([1.0, 1.0], dtype=np.float32))


def test_compute_td_rewards_and_done_terminal_window():
    episode_indices = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    frame_indices = np.array([0, 8, 9, 0, 10], dtype=np.int64)
    episode_lengths = {0: 10, 1: 10}
    episode_info = {
        0: EpisodeTargetInfo(episode_index=0, task_index=0, length=10, success=True),
        1: EpisodeTargetInfo(episode_index=1, task_index=0, length=10, success=False),
    }

    rewards, done = compute_td_rewards_and_done(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_lengths=episode_lengths,
        episode_info=episode_info,
        terminal_window=1,
        success_reward=1.0,
        failure_reward=-0.6,
    )

    expected_rewards = np.array([0.0, 0.0, 1.0, 0.0, -0.6], dtype=np.float32)
    expected_done = np.array([0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    assert np.allclose(rewards, expected_rewards)
    assert np.allclose(done, expected_done)


def test_compute_td_loss_weights_expert_and_autonomous_only():
    episode_indices = np.array([0, 0, 1, 2], dtype=np.int64)
    episode_trajectory_types = {
        0: TRAJECTORY_EXPERT,
        1: TRAJECTORY_INTERVENTION,
        2: TRAJECTORY_AUTONOMOUS,
    }

    loss_weights = compute_td_loss_weights(
        episode_indices=episode_indices,
        episode_trajectory_types=episode_trajectory_types,
    )

    assert np.allclose(loss_weights, np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32))


def test_compute_td_value_targets_bellman_and_clamp():
    rewards = np.array([0.0, 1.0, -0.6], dtype=np.float32)
    done = np.array([0.0, 1.0, 1.0], dtype=np.float32)
    next_values = np.array([0.5, 0.2, 0.2], dtype=np.float32)

    targets = compute_td_value_targets(
        rewards=rewards,
        done=done,
        next_values=next_values,
        gamma=0.995,
        clip_min=-1.0,
        clip_max=1.0,
    )

    expected = np.array([0.5 * 0.995, 1.0, -0.6], dtype=np.float32)
    assert np.allclose(targets, expected)


def test_rise_progress_td_masks_expert_progress_and_autonomous_td_only():
    episode_indices = np.array([0, 0, 1, 2], dtype=np.int64)
    frame_indices = np.array([0, 1, 0, 0], dtype=np.int64)
    episode_lengths = {0: 4, 1: 2, 2: 3}
    episode_trajectory_types = {
        0: TRAJECTORY_EXPERT,
        1: TRAJECTORY_INTERVENTION,
        2: TRAJECTORY_AUTONOMOUS,
    }

    progress_targets, progress_weights = compute_progress_value_targets(
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        episode_lengths=episode_lengths,
        episode_trajectory_types=episode_trajectory_types,
    )
    td_weights = compute_td_loss_weights(
        episode_indices=episode_indices,
        episode_trajectory_types=episode_trajectory_types,
    )

    assert np.allclose(progress_weights, np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32))
    assert np.allclose(td_weights, np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32))
    assert np.allclose(progress_targets[0], 0.0)
    assert np.allclose(progress_targets[1], 0.25)


def test_project_values_to_bins_interpolates_between_neighbors():
    centers = build_bin_centers(num_bins=3, bin_min=-1.0, bin_max=0.0)
    values = torch.tensor([-1.0, -0.5, -0.25, 0.0], dtype=torch.float32)
    target = project_values_to_bins(values, centers)

    assert target.shape == (4, 3)
    assert torch.allclose(target[0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(target[1], torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)
    assert torch.allclose(target[2], torch.tensor([0.0, 0.5, 0.5]), atol=1e-6)
    assert torch.allclose(target[3], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)
    assert torch.allclose(target.sum(dim=-1), torch.ones(4), atol=1e-6)


def test_expected_value_from_logits_matches_bin_center_weighting():
    centers = build_bin_centers(num_bins=3, bin_min=-1.0, bin_max=0.0)
    logits = torch.tensor(
        [
            [100.0, -100.0, -100.0],
            [-100.0, -100.0, 100.0],
        ],
        dtype=torch.float32,
    )
    expected = expected_value_from_logits(logits, centers)
    assert torch.allclose(expected, torch.tensor([-1.0, 0.0]), atol=1e-5)


def test_should_use_td_loss_respects_td_start_step():
    cfg = ValueTargetsConfig(mode="rise_progress_td", td_start_step=100)
    assert not _should_use_td_loss(cfg, 99)
    assert _should_use_td_loss(cfg, 100)
    assert _should_use_td_loss(cfg, 101)


def test_should_use_td_loss_from_step_zero_by_default():
    cfg = ValueTargetsConfig(mode="rise_progress_td")
    assert _should_use_td_loss(cfg, 0)
    assert _should_use_td_loss(ValueTargetsConfig(mode="rise_td"), 0)
    assert not _should_use_td_loss(ValueTargetsConfig(mode="rise_progress"), 0)
    assert not _should_use_td_loss(None, 0)


def test_value_targets_config_rejects_td_start_step_for_rise_td():
    cfg = ValueTargetsConfig(mode="rise_td", td_start_step=100)
    try:
        cfg.validate()
    except ValueError as exc:
        assert "rise_td" in str(exc)
    else:
        raise AssertionError("Expected ValueError for rise_td with td_start_step > 0")
