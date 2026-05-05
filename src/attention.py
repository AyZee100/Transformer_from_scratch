"""Scaled dot-product attention and multi-head attention.

Mask convention: bool tensor; True = attend, False = block.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.

    Shapes:
        query: [..., q, d_k]
        key:   [..., k, d_k]
        value: [..., k, d_v]
        mask:  broadcastable to [..., q, k]; bool, True = attend.
    Returns (output [..., q, d_v], attn_weights [..., q, k]).
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == False, float("-inf"))  # noqa: E712

    attn_weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn_weights = dropout(attn_weights)

    output = torch.matmul(attn_weights, value)
    return output, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # One Linear per role; we reshape its output into heads.
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(p=dropout)
        self.last_attn_weights: Optional[torch.Tensor] = None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, d_model] -> [B, n_heads, T, d_k]
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_k).transpose(1, 2).contiguous()

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, n_heads, T, d_k] -> [B, T, d_model]
        b, h, t, d = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, h * d)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self._split_heads(self.W_q(query))
        k = self._split_heads(self.W_k(key))
        v = self._split_heads(self.W_v(value))

        # Add a heads axis to 3D masks so they broadcast.
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)

        attn_out, attn_weights = scaled_dot_product_attention(
            q, k, v, mask=mask, dropout=self.attn_dropout
        )
        self.last_attn_weights = attn_weights.detach()

        return self.W_o(self._merge_heads(attn_out))


if __name__ == "__main__":
    torch.manual_seed(0)

    batch, seq_q, seq_k, d_k, d_v = 2, 5, 7, 16, 16
    q = torch.randn(batch, seq_q, d_k)
    k = torch.randn(batch, seq_k, d_k)
    v = torch.randn(batch, seq_k, d_v)
    out, attn = scaled_dot_product_attention(q, k, v)
    assert out.shape == (batch, seq_q, d_v)
    assert attn.shape == (batch, seq_q, seq_k)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(batch, seq_q), atol=1e-5)
    print(f"Test 1 (shapes & softmax sums to 1): PASS  out={tuple(out.shape)}  attn={tuple(attn.shape)}")

    n_heads = 4
    q4 = torch.randn(batch, n_heads, seq_q, d_k)
    k4 = torch.randn(batch, n_heads, seq_k, d_k)
    v4 = torch.randn(batch, n_heads, seq_k, d_v)
    out4, attn4 = scaled_dot_product_attention(q4, k4, v4)
    assert out4.shape == (batch, n_heads, seq_q, d_v)
    assert attn4.shape == (batch, n_heads, seq_q, seq_k)
    print(f"Test 2 (4D batched / heads dim): PASS  out={tuple(out4.shape)}  attn={tuple(attn4.shape)}")

    L = 6
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool))
    qm = torch.randn(1, L, d_k); km = torch.randn(1, L, d_k); vm = torch.randn(1, L, d_v)
    out_m, attn_m = scaled_dot_product_attention(qm, km, vm, mask=causal)
    upper = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    assert torch.all(attn_m[0][upper] == 0)
    assert torch.allclose(attn_m.sum(dim=-1), torch.ones(1, L), atol=1e-5)
    print("Test 3 (causal mask blocks future positions, rows still sum to 1): PASS")

    q2 = torch.tensor([[[1.0, 0.0]]])
    k2 = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    v2 = torch.tensor([[[2.0, 2.0], [4.0, 4.0]]])
    out2, attn2 = scaled_dot_product_attention(q2, k2, v2)
    assert torch.allclose(attn2, torch.tensor([[[0.5, 0.5]]]), atol=1e-6)
    assert torch.allclose(out2, torch.tensor([[[3.0, 3.0]]]), atol=1e-6)
    print("Test 4 (hand-checked tiny example: uniform attn -> mean of values): PASS")

    d_model, n_heads = 64, 8
    batch, seq_q, seq_k = 3, 10, 12
    mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads, dropout=0.0)
    mha.eval()

    Q = torch.randn(batch, seq_q, d_model)
    K = torch.randn(batch, seq_k, d_model)
    V = torch.randn(batch, seq_k, d_model)
    out_mha = mha(Q, K, V)
    assert out_mha.shape == (batch, seq_q, d_model)
    assert mha.last_attn_weights.shape == (batch, n_heads, seq_q, seq_k)
    print(f"Test 5 (MHA shapes): PASS  out={tuple(out_mha.shape)}  attn={tuple(mha.last_attn_weights.shape)}")

    L = 8
    x = torch.randn(batch, L, d_model)
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool))
    out_self = mha(x, x, x, mask=causal)
    assert out_self.shape == (batch, L, d_model)
    upper = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    assert mha.last_attn_weights[..., upper].abs().max().item() == 0.0
    row_sums = mha.last_attn_weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
    print("Test 6 (MHA self-attn + causal mask blocks future): PASS")

    try:
        MultiHeadAttention(d_model=64, n_heads=7)
    except ValueError as e:
        print(f"Test 7 (rejects bad d_model/n_heads): PASS  ({e})")
    else:
        raise AssertionError("MHA should have raised ValueError for d_model=64, n_heads=7")

    expected_params = 4 * (d_model * d_model + d_model)
    actual_params = sum(p.numel() for p in mha.parameters())
    assert actual_params == expected_params
    print(f"Test 8 (parameter count = 4 * (d_model^2 + d_model) = {expected_params}): PASS")

    print("\nAll Step 3 + Step 4 tests passed.")
