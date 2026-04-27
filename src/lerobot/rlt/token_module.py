from __future__ import annotations

import torch
from torch import nn

from lerobot.rlt.configuration_rlt import RLTTokenConfig


class RLTokenModule(nn.Module):
    """3-layer encoder + causal teacher-forcing decoder for RL Token reconstruction."""

    def __init__(self, cfg: RLTTokenConfig):
        super().__init__()
        self.cfg = cfg
        self.rl_embedding = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_encoder_layers)

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # 这里用 decoder-only causal Transformer；不用 nn.TransformerDecoder，避免额外 cross-attention。
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=cfg.num_decoder_layers)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.final_ln = nn.LayerNorm(cfg.d_model)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.rl_embedding, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def encode(self, z: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        z = z.detach()
        batch_size = z.shape[0]
        rl = self.rl_embedding.expand(batch_size, 1, -1)
        enc_in = torch.cat([z, rl], dim=1)
        src_key_padding_mask = None
        if pad_mask is not None:
            rl_valid = torch.ones(batch_size, 1, dtype=torch.bool, device=z.device)
            src_key_padding_mask = ~torch.cat([pad_mask, rl_valid], dim=1)
        enc_out = self.encoder(enc_in, src_key_padding_mask=src_key_padding_mask)
        return self.final_ln(enc_out[:, -1, :])

    def decode(
        self,
        z_rl: torch.Tensor,
        z_target: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_target = z_target.detach()
        batch_size, seq_len, _ = z_target.shape
        # teacher-forcing: [z_rl, z_1, ..., z_{M-1}] 预测 [z_1, ..., z_M]。
        dec_in = torch.cat([z_rl[:, None, :], z_target[:, :-1, :]], dim=1)
        causal_mask = self._make_causal_mask(seq_len, z_target.device)

        key_padding_mask = None
        if pad_mask is not None:
            rl_valid = torch.ones(batch_size, 1, dtype=torch.bool, device=z_target.device)
            key_padding_mask = ~torch.cat([rl_valid, pad_mask[:, :-1]], dim=1)

        dec_out = self.decoder(dec_in, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        return self.out_proj(dec_out)

    def forward(
        self,
        z: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        z_target = z.detach()
        z_rl = self.encode(z_target, pad_mask=pad_mask)
        pred_z = self.decode(z_rl, z_target, pad_mask=pad_mask)
        return pred_z, z_target, pad_mask

    def reconstruction_loss(self, z: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        pred_z, z_target, valid = self.forward(z, pad_mask=pad_mask)
        loss_per_token = (pred_z - z_target).pow(2).mean(dim=-1)
        if valid is None:
            return loss_per_token.mean()
        valid_f = valid.float()
        return (loss_per_token * valid_f).sum() / valid_f.sum().clamp_min(1.0)

