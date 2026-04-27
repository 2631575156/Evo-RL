#!/usr/bin/env python

from lerobot.policies.rlt.chunk_dataset import episode_success_to_float, make_chunk_starts, make_reward_chunk


def test_make_chunk_starts_stride_two_with_terminal_start() -> None:
    assert make_chunk_starts(num_steps=25, chunk_length=10, stride=2) == [0, 2, 4, 6, 8, 10, 12, 14, 15]


def test_sparse_terminal_reward_only() -> None:
    assert episode_success_to_float("success") == 1.0
    assert episode_success_to_float("failure") == 0.0
    assert make_reward_chunk(start=0, chunk_length=10, episode_len=25, episode_success=1, gamma=0.999) == 0.0
    assert make_reward_chunk(start=15, chunk_length=10, episode_len=25, episode_success=1, gamma=0.999) > 0.0
