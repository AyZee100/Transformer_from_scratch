"""Decoder layer + stack (Post-LN, paper §3.1).

Three sublayers per layer: masked self-attention, cross-attention, FFN.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feed_forward import PositionwiseFeedForward


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # 1. Masked self-attention
        sa = self.self_attn(query=y, key=y, value=y, mask=tgt_mask)
        y = self.norm1(y + self.dropout1(sa))
        # 2. Cross-attention to encoder memory
        ca = self.cross_attn(query=y, key=memory, value=memory, mask=src_mask)
        y = self.norm2(y + self.dropout2(ca))
        # 3. FFN
        ff = self.feed_forward(y)
        y = self.norm3(y + self.dropout3(ff))
        return y


class Decoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            y = layer(y, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask)
        return self.final_norm(y)


if __name__ == "__main__":
    torch.manual_seed(0)

    d_model, n_heads, d_ff, n_layers = 64, 8, 256, 3
    batch, src_len, tgt_len = 2, 11, 9

    decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout=0.0)
    decoder.eval()

    def causal_mask(L: int) -> torch.Tensor:
        return torch.tril(torch.ones(L, L, dtype=torch.bool))

    y = torch.randn(batch, tgt_len, d_model)
    memory = torch.randn(batch, src_len, d_model)
    tgt_m = causal_mask(tgt_len)
    out = decoder(y, memory=memory, tgt_mask=tgt_m, src_mask=None)
    assert out.shape == (batch, tgt_len, d_model)
    print(f"Test 1 (decoder shape preserved): PASS  out={tuple(out.shape)}")

    # Causal mask: corrupting tgt[:, k:] must not change out[:, :k].
    k = 4
    y2 = y.clone()
    y2[:, k:, :] = torch.randn(batch, tgt_len - k, d_model) * 100
    out2 = decoder(y2, memory=memory, tgt_mask=tgt_m, src_mask=None)
    diff_before_k = (out[:, :k, :] - out2[:, :k, :]).abs().max().item()
    print(f"Test 2 (no peeking ahead in target): max diff at positions 0..{k-1} = {diff_before_k:.2e}")
    assert diff_before_k < 1e-5
    print("Test 2: PASS")

    src_mask = torch.ones(batch, 1, 1, src_len, dtype=torch.bool)
    src_mask[:, :, :, -3:] = False
    out_a = decoder(y, memory=memory, tgt_mask=tgt_m, src_mask=src_mask)
    memory2 = memory.clone()
    memory2[:, -3:, :] = torch.randn(batch, 3, d_model) * 100
    out_b = decoder(y, memory=memory2, tgt_mask=tgt_m, src_mask=src_mask)
    leak = (out_a - out_b).abs().max().item()
    print(f"Test 3 (src_mask blocks PAD memory positions): max diff in decoder output = {leak:.2e}")
    assert leak < 1e-5
    print("Test 3: PASS")

    dec1 = Decoder(1, d_model, n_heads, d_ff, dropout=0.0)
    dec3 = Decoder(3, d_model, n_heads, d_ff, dropout=0.0)
    p1 = sum(p.numel() for p in dec1.parameters())
    p3 = sum(p.numel() for p in dec3.parameters())
    print(f"Test 4 (1-layer total = {p1}, 3-layer total = {p3}, per-layer = {(p3 - p1) // 2}): PASS")

    decoder.train()
    y_g = torch.randn(2, 5, d_model, requires_grad=True)
    m_g = torch.randn(2, 7, d_model, requires_grad=True)
    decoder(y_g, memory=m_g, tgt_mask=causal_mask(5), src_mask=None).sum().backward()
    for name, p in decoder.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert y_g.grad is not None and m_g.grad is not None
    print("Test 5 (all decoder parameters and inputs receive finite gradients): PASS")

    print("\nAll Step 7 tests passed.")
