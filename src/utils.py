"""Mask helpers and the Noam learning-rate schedule.

Mask convention: bool, True = attend, False = block.
"""

from __future__ import annotations

import torch


def make_pad_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """[batch, seq_len] -> [batch, 1, 1, seq_len] bool, True where token != PAD."""
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """[seq_len, seq_len] lower-triangular bool mask."""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def make_tgt_mask(tgt: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Combined causal + tgt-padding mask: [batch, 1, tgt_len, tgt_len]."""
    _, tgt_len = tgt.shape
    pad_mask = make_pad_mask(tgt, pad_idx)
    causal = make_causal_mask(tgt_len, device=tgt.device)
    return pad_mask & causal


def noam_lr_lambda(d_model: int, warmup_steps: int):
    """Noam schedule (paper §5.3 Eq. 3) returning a multiplier for LambdaLR.

    lr(step) = d_model^-0.5 * min(step^-0.5, step * warmup_steps^-1.5)
    """
    if warmup_steps <= 0:
        raise ValueError("warmup_steps must be positive")

    def lr_lambda(step: int) -> float:
        s = max(step, 1)
        return (d_model ** -0.5) * min(s ** -0.5, s * warmup_steps ** -1.5)

    return lr_lambda


def count_parameters(module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
