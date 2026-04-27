#!/usr/bin/env python

import numpy as np

from lerobot.policies.rlt.replay_buffer import RLTReplayBuffer


def _item(index: int) -> dict:
    return {
        "x": np.zeros(6, dtype=np.float32),
        "action_chunk": np.zeros(4, dtype=np.float32),
        "reference_chunk": np.zeros(4, dtype=np.float32),
        "reward_chunk": np.float32(index),
        "done": np.bool_(False),
        "next_x": np.zeros(6, dtype=np.float32),
        "next_reference_chunk": np.zeros(4, dtype=np.float32),
        "is_intervention": np.bool_(False),
        "episode_index": np.int64(0),
        "start_step": np.int64(index),
    }


def test_replay_roundtrip(tmp_path) -> None:
    replay = RLTReplayBuffer(capacity=8)
    replay.extend([_item(0), _item(1), _item(2)])
    replay.save(tmp_path, meta={"format": "rlt_replay_v1"})

    loaded = RLTReplayBuffer.load(tmp_path)
    batch = loaded.sample(2)
    assert len(loaded) == 3
    assert batch.x.shape == (2, 6)
    assert batch.action_chunk.shape == (2, 4)
