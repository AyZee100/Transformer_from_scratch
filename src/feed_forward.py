"""Position-wise feed-forward sublayer (paper Eq. 2)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # nn.Linear acts on the last dim, so per-position application is automatic.
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


if __name__ == "__main__":
    torch.manual_seed(0)

    d_model, d_ff = 64, 256
    batch, seq_len = 4, 17
    ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=0.0)
    ffn.eval()

    x = torch.randn(batch, seq_len, d_model)
    y = ffn(x)
    assert y.shape == x.shape
    print(f"Test 1 (shape preserved): PASS  in={tuple(x.shape)}  out={tuple(y.shape)}")

    # FFN must apply identically per position — permuting input rows must
    # produce the same permutation in the output.
    perm = torch.randperm(seq_len)
    y_orig = ffn(x)
    y_perm = ffn(x[:, perm, :])
    assert torch.allclose(y_orig[:, perm, :], y_perm, atol=1e-6)
    print("Test 2 (position-wise: same MLP at every position, no cross-position mixing): PASS")

    expected = (d_model * d_ff + d_ff) + (d_ff * d_model + d_model)
    actual = sum(p.numel() for p in ffn.parameters())
    assert actual == expected
    print(f"Test 3 (parameter count = {expected}): PASS")

    ffn.train()
    x_g = torch.randn(2, 5, d_model, requires_grad=True)
    ffn(x_g).sum().backward()
    for name, p in ffn.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    print("Test 4 (all parameters receive finite gradients): PASS")

    print("\nAll Step 5 tests passed.")
