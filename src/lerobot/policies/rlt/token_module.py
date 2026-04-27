#!/usr/bin/env python

from __future__ import annotations

import torch
from torch import Tensor, nn


class ThreeLayerMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, activation: type[nn.Module] = nn.SiLU) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            activation(),
            nn.Linear(hidden_dim, hidden_dim),
            activation(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class RLTTokenEncoder(nn.Module):
    def __init__(self, token_dim: int = 2048, hidden_dim: int = 4096, out_dim: int = 2048) -> None:
        super().__init__()
        self.e_rl = nn.Parameter(torch.zeros(token_dim))
        nn.init.normal_(self.e_rl, std=0.02)
        self.mlp = ThreeLayerMLP(token_dim * 3, hidden_dim, out_dim)

    def forward(self, z: Tensor, mask: Tensor) -> Tensor:
        mask_bool = mask.to(torch.bool)
        mask_f = mask_bool.to(z.dtype).unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        z_mean = (z * mask_f).sum(dim=1) / denom

        # 全 padding 时 max 没有真实语义，这里置零避免 -1e9 污染训练。
        z_masked = z.masked_fill(~mask_bool.unsqueeze(-1), -1e9)
        z_max = z_masked.max(dim=1).values
        z_max = torch.where(mask_bool.any(dim=1, keepdim=True), z_max, torch.zeros_like(z_max))

        e = self.e_rl.unsqueeze(0).expand(z.shape[0], -1)
        return self.mlp(torch.cat([z_mean, z_max, e], dim=-1))


class RLTDecoderBlock(nn.Module):
    def __init__(self, dim: int = 2048, heads: int = 8, ffn_hidden_dim: int = 4096) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = ThreeLayerMLP(dim, ffn_hidden_dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, y: Tensor, z_rl: Tensor, causal_mask: Tensor, key_padding_mask: Tensor | None) -> Tensor:
        h = self.norm1(y)
        h, _ = self.self_attn(
            h,
            h,
            h,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        y = y + h

        h = self.norm2(y)
        memory = z_rl.unsqueeze(1)
        h, _ = self.cross_attn(h, memory, memory, need_weights=False)
        y = y + h

        return y + self.ffn(self.norm3(y))


class RLTTokenDecoder(nn.Module):
    def __init__(self, dim: int = 2048, layers: int = 3, heads: int = 8, ffn_hidden_dim: int = 4096) -> None:
        super().__init__()
        self.bos = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.bos, std=0.02)
        self.blocks = nn.ModuleList([RLTDecoderBlock(dim, heads, ffn_hidden_dim) for _ in range(layers)])
        self.out = nn.Linear(dim, dim)

    def forward_teacher_forcing(self, z_rl: Tensor, z_target: Tensor, mask: Tensor) -> Tensor:
        bsz, num_tokens, dim = z_target.shape
        bos = self.bos.view(1, 1, dim).expand(bsz, 1, dim)
        dec_in = torch.cat([bos, z_target[:, :-1].detach()], dim=1)

        causal_mask = torch.triu(
            torch.ones(num_tokens, num_tokens, device=z_target.device, dtype=torch.bool),
            diagonal=1,
        )
        key_padding_mask = ~mask.to(torch.bool)

        y = dec_in
        for block in self.blocks:
            y = block(y, z_rl, causal_mask, key_padding_mask)
        return self.out(y)


def deterministic_uniform_subsample(z: Tensor, mask: Tensor, max_tokens: int) -> tuple[Tensor, Tensor]:
    """确定性下采样，保证 token train / online / eval 的输入一致。"""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    num_tokens = z.shape[1]
    if num_tokens <= max_tokens:
        return z, mask
    idx = torch.linspace(0, num_tokens - 1, steps=max_tokens, device=z.device).round().long()
    return z.index_select(1, idx), mask.index_select(1, idx)


class RLTTokenModule(nn.Module):
    def __init__(
        self,
        *,
        vla_embedding_dim: int = 2048,
        rl_token_dim: int = 2048,
        encoder_hidden_dim: int = 4096,
        decoder_layers: int = 3,
        decoder_heads: int = 8,
        decoder_ffn_hidden_dim: int = 4096,
        max_reconstruct_tokens: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = RLTTokenEncoder(vla_embedding_dim, encoder_hidden_dim, rl_token_dim)
        self.decoder = RLTTokenDecoder(rl_token_dim, decoder_layers, decoder_heads, decoder_ffn_hidden_dim)
        self.input_proj = (
            nn.Identity() if vla_embedding_dim == rl_token_dim else nn.Linear(vla_embedding_dim, rl_token_dim)
        )
        self.target_proj = (
            nn.Identity() if rl_token_dim == vla_embedding_dim else nn.Linear(rl_token_dim, vla_embedding_dim)
        )
        self.max_reconstruct_tokens = int(max_reconstruct_tokens)

    def encode(self, z: Tensor, mask: Tensor) -> Tensor:
        z, mask = deterministic_uniform_subsample(z, mask, self.max_reconstruct_tokens)
        return self.encoder(z.detach().to(torch.float32), mask)

    def reconstruction_loss(self, z: Tensor, mask: Tensor) -> Tensor:
        z = z.detach().to(torch.float32)
        z, mask = deterministic_uniform_subsample(z, mask, self.max_reconstruct_tokens)
        z_rl = self.encoder(z, mask)
        dec_target = self.input_proj(z)
        pred = self.decoder.forward_teacher_forcing(z_rl, dec_target, mask)
        pred = self.target_proj(pred)
        loss_per_token = ((pred - z) ** 2).mean(dim=-1)
        mask_f = mask.to(loss_per_token.dtype)
        return (loss_per_token * mask_f).sum() / mask_f.sum().clamp_min(1.0)
