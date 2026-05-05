"""Full encoder-decoder Transformer (Vaswani et al. 2017)."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .positional_encoding import PositionalEncoding
from .encoder import Encoder
from .decoder import Decoder
from .utils import make_pad_mask, make_tgt_mask


class TokenEmbedding(nn.Module):
    """nn.Embedding with paper §3.4 sqrt(d_model) scaling."""

    def __init__(self, vocab_size: int, d_model: int, pad_idx: int = 0):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.scale = math.sqrt(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embedding(tokens) * self.scale


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 2048,
        max_len: int = 5000,
        dropout: float = 0.1,
        pad_idx: int = 0,
        share_embeddings: bool = False,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.share_embeddings = share_embeddings

        self.src_tok_emb = TokenEmbedding(src_vocab_size, d_model, pad_idx=pad_idx)
        self.src_pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.tgt_tok_emb = TokenEmbedding(tgt_vocab_size, d_model, pad_idx=pad_idx)
        self.tgt_pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.output_projection = nn.Linear(d_model, tgt_vocab_size, bias=False)

        if share_embeddings:
            if src_vocab_size != tgt_vocab_size:
                raise ValueError(
                    "share_embeddings=True requires src_vocab_size == tgt_vocab_size"
                )
            self.tgt_tok_emb.embedding.weight = self.src_tok_emb.embedding.weight
            self.output_projection.weight = self.src_tok_emb.embedding.weight

        self._init_parameters()

    def _init_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.src_pos_enc(self.src_tok_emb(src))
        return self.encoder(x, src_mask=src_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        y = self.tgt_pos_enc(self.tgt_tok_emb(tgt))
        return self.decoder(y, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        src_mask = make_pad_mask(src, self.pad_idx)
        tgt_mask = make_tgt_mask(tgt, self.pad_idx)
        memory = self.encode(src, src_mask=src_mask)
        hidden = self.decode(tgt, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask)
        return self.output_projection(hidden)

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: int = 64,
    ) -> torch.Tensor:
        """Generate one token at a time taking the argmax. No KV cache."""
        self.eval()
        src_mask = make_pad_mask(src, self.pad_idx)
        memory = self.encode(src, src_mask=src_mask)

        batch = src.size(0)
        device = src.device

        tgt = torch.full((batch, 1), bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            tgt_mask = make_tgt_mask(tgt, self.pad_idx)
            hidden = self.decode(tgt, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask)
            next_logits = self.output_projection(hidden[:, -1, :])
            next_token = next_logits.argmax(dim=-1, keepdim=True)
            # Once finished, keep emitting EOS so other rows can finish in peace.
            next_token = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_token, eos_idx),
                next_token,
            )
            tgt = torch.cat([tgt, next_token], dim=1)
            finished = finished | (next_token.squeeze(1) == eos_idx)
            if finished.all():
                break

        return tgt


if __name__ == "__main__":
    torch.manual_seed(0)

    cfg = dict(
        src_vocab_size=50, tgt_vocab_size=50,
        d_model=32, n_heads=4, n_layers=2, d_ff=64,
        max_len=128, dropout=0.0, pad_idx=0, share_embeddings=False,
    )
    model = Transformer(**cfg)
    model.eval()

    PAD, BOS, EOS = 0, 1, 2
    batch, src_len, tgt_len = 3, 7, 5
    src = torch.randint(3, cfg["src_vocab_size"], (batch, src_len))
    tgt = torch.randint(3, cfg["tgt_vocab_size"], (batch, tgt_len))
    src[0, -2:] = PAD
    src[1, -1:] = PAD

    logits = model(src, tgt)
    assert logits.shape == (batch, tgt_len, cfg["tgt_vocab_size"])
    print(f"Test 1 (forward shape): PASS  logits={tuple(logits.shape)}")

    out = model.greedy_decode(src, bos_idx=BOS, eos_idx=EOS, max_len=10)
    assert out.dim() == 2 and out.size(0) == batch
    assert (out[:, 0] == BOS).all()
    print(f"Test 2 (greedy_decode starts with BOS, shape OK): PASS  shape={tuple(out.shape)}")

    model_tied = Transformer(**{**cfg, "share_embeddings": True})
    assert model_tied.src_tok_emb.embedding.weight.data_ptr() == \
           model_tied.tgt_tok_emb.embedding.weight.data_ptr()
    assert model_tied.src_tok_emb.embedding.weight.data_ptr() == \
           model_tied.output_projection.weight.data_ptr()
    p_untied = sum(p.numel() for p in model.parameters())
    p_tied = sum(p.numel() for p in model_tied.parameters())
    print(f"Test 3 (weight tying): PASS  untied params={p_untied}, tied params={p_tied}")
    assert p_tied < p_untied

    model.train()
    model(src, tgt).sum().backward()
    n_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
    n_total = sum(1 for _ in model.parameters())
    assert n_with_grad == n_total
    print(f"Test 4 (full backward, all {n_total} parameters got gradients): PASS")

    model.eval()
    logits_a = model(src, tgt)
    tgt2 = tgt.clone()
    tgt2[:, -2:] = torch.randint(3, cfg["tgt_vocab_size"], (batch, 2))
    logits_b = model(src, tgt2)
    early_diff = (logits_a[:, :-2, :] - logits_b[:, :-2, :]).abs().max().item()
    print(f"Test 5 (full-model causal mask): max diff at early positions = {early_diff:.2e}")
    assert early_diff < 1e-5
    print("Test 5: PASS")

    print("\nAll Step 8 tests passed.")
