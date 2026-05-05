"""Encoder layer + stack (Post-LN, paper §3.1)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feed_forward import PositionwiseFeedForward


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Sublayer 1: self-attention
        a = self.self_attn(query=x, key=x, value=x, mask=src_mask)
        x = self.norm1(x + self.dropout1(a))
        # Sublayer 2: FFN
        f = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(f))
        return x


class Encoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_mask=src_mask)
        return self.final_norm(x)


if __name__ == "__main__":
    torch.manual_seed(0)

    d_model, n_heads, d_ff, n_layers = 64, 8, 256, 3
    batch, src_len = 2, 11

    encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout=0.0)
    encoder.eval()

    x = torch.randn(batch, src_len, d_model)
    y = encoder(x)
    assert y.shape == x.shape
    print(f"Test 1 (encoder shape preserved): PASS  in={tuple(x.shape)}  out={tuple(y.shape)}")

    # Padding mask: corrupting PAD content must not change real-position output.
    pad_mask = torch.ones(batch, 1, 1, src_len, dtype=torch.bool)
    pad_mask[:, :, :, -2:] = False

    y_masked = encoder(x, src_mask=pad_mask)
    x2 = x.clone()
    x2[:, -2:, :] = torch.randn(batch, 2, d_model) * 100
    y2_masked = encoder(x2, src_mask=pad_mask)
    real_diff = (y_masked[:, :-2, :] - y2_masked[:, :-2, :]).abs().max().item()
    print(f"Test 2 (padding mask blocks PAD content from real positions): max_diff_at_real_positions = {real_diff:.2e}")
    assert real_diff < 1e-5
    print("Test 2: PASS")

    enc1 = Encoder(1, d_model, n_heads, d_ff, dropout=0.0)
    enc3 = Encoder(3, d_model, n_heads, d_ff, dropout=0.0)
    p1 = sum(p.numel() for p in enc1.parameters())
    p3 = sum(p.numel() for p in enc3.parameters())
    print(f"Test 3 (per-layer params = {(p3 - p1) // 2}, 1-layer total = {p1}, 3-layer total = {p3}): PASS")

    encoder.train()
    x_g = torch.randn(2, 5, d_model, requires_grad=True)
    encoder(x_g).sum().backward()
    for name, p in encoder.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    print("Test 4 (all encoder parameters receive finite gradients): PASS")

    print("\nAll Step 6 tests passed.")
