"""Sinusoidal positional encoding (Vaswani et al. 2017, Eq. 3)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 1 / 10000^(2i/d_model), computed in log space for stability.
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model] for broadcasting

        # Non-trainable; moves with .to(device) and is in state_dict.
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


if __name__ == "__main__":
    import os

    torch.manual_seed(0)
    d_model, seq_len, batch = 64, 50, 2
    pe_module = PositionalEncoding(d_model=d_model, max_len=128, dropout=0.0)
    x = torch.zeros(batch, seq_len, d_model)
    y = pe_module(x)

    print(f"Input  shape: {tuple(x.shape)}")
    print(f"Output shape: {tuple(y.shape)}")
    print(f"PE buffer shape: {tuple(pe_module.pe.shape)}")
    print(f"PE[pos=0, dims 0..7]: {pe_module.pe[0, 0, :8].tolist()}")
    print(f"PE[pos=1, dims 0..7]: {pe_module.pe[0, 1, :8].tolist()}")

    assert torch.allclose(pe_module.pe[0, 0, 0::2], torch.zeros(d_model // 2))
    assert torch.allclose(pe_module.pe[0, 0, 1::2], torch.ones(d_model // 2))
    print("Sanity check passed: PE[0, 0, :] alternates sin(0)=0 and cos(0)=1.")

    try:
        import matplotlib.pyplot as plt

        os.makedirs("presentation/figures", exist_ok=True)
        out_path = os.path.join("presentation", "figures", "positional_encoding.png")
        plt.figure(figsize=(10, 6))
        plt.imshow(pe_module.pe[0].numpy(), aspect="auto", cmap="viridis")
        plt.xlabel("Embedding dimension i")
        plt.ylabel("Position in sequence (pos)")
        plt.title("Sinusoidal Positional Encoding (max_len=128, d_model=64)")
        plt.colorbar(label="PE value")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved heatmap -> {out_path}")
    except ImportError:
        print("matplotlib not available; skipped heatmap.")
