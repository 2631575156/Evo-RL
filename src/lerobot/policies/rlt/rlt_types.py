#!/usr/bin/env python

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass
class RLTTransition:
    x: Tensor
    action_chunk: Tensor
    reference_chunk: Tensor
    reward_chunk: Tensor
    done: Tensor
    next_x: Tensor
    next_reference_chunk: Tensor
    is_intervention: Tensor
    episode_index: Tensor
    start_step: Tensor
