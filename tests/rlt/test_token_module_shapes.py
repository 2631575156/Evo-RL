#!/usr/bin/env python

import torch

from lerobot.policies.rlt.token_module import RLTTokenModule


def test_token_module_shapes_and_detached_input() -> None:
    module = RLTTokenModule(
        vla_embedding_dim=32,
        rl_token_dim=32,
        encoder_hidden_dim=64,
        decoder_layers=1,
        decoder_heads=4,
        decoder_ffn_hidden_dim=64,
        max_reconstruct_tokens=64,
    )
    tokens = torch.randn(2, 128, 32, requires_grad=True)
    mask = torch.ones(2, 128, dtype=torch.bool)

    z_rl = module.encode(tokens, mask)
    loss = module.reconstruction_loss(tokens, mask)
    loss.backward()

    assert z_rl.shape == (2, 32)
    assert loss.ndim == 0
    assert tokens.grad is None
    assert any(param.grad is not None for param in module.parameters())
