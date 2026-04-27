#!/usr/bin/env python

import torch

from lerobot.policies.rlt.configuration_rlt import RLTActorCriticConfig
from lerobot.policies.rlt.td3_trainer import apply_reference_dropout, reference_dropout_probability


def test_reference_dropout_sets_beta_zero() -> None:
    cfg = RLTActorCriticConfig(reference_dropout_min=1.0, reference_dropout_max=1.0)
    ref = torch.ones(4, 8)
    dropped, beta_eff, mask = apply_reference_dropout(ref, step=0, cfg=cfg)
    assert mask.all()
    assert dropped.eq(0).all()
    assert beta_eff.eq(0).all()


def test_reference_dropout_schedule() -> None:
    assert reference_dropout_probability(0, 0.05, 0.50, 100) == 0.05
    assert reference_dropout_probability(100, 0.05, 0.50, 100) == 0.50
