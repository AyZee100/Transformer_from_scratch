"""Reverse-sequence dataset.

Vocab: 0=PAD, 1=BOS, 2=EOS, 3..(2+n_content)=content tokens.
Each example: random content sequence and its reverse, both wrapped in BOS/EOS
and padded to a fixed length.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Vocab:
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    n_content: int = 16

    @property
    def size(self) -> int:
        return 3 + self.n_content

    @property
    def content_start(self) -> int:
        return 3

    @property
    def content_end(self) -> int:
        return 3 + self.n_content


class ReverseDataset(Dataset):
    def __init__(
        self,
        vocab: Vocab,
        min_len: int = 5,
        max_len: int = 10,
        num_examples: int = 10_000,
        seed: int = 0,
    ):
        if min_len < 1 or max_len < min_len:
            raise ValueError("Require 1 <= min_len <= max_len")

        self.vocab = vocab
        self.min_len = min_len
        self.max_len = max_len
        self.num_examples = num_examples
        # BOS + content + EOS, padded to max_len + 2.
        self.max_src = max_len + 2
        self.max_tgt = max_len + 2
        self._gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.num_examples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        v = self.vocab
        L = int(torch.randint(self.min_len, self.max_len + 1, (1,), generator=self._gen).item())
        content = torch.randint(
            v.content_start, v.content_end, (L,), generator=self._gen, dtype=torch.long
        )

        src = torch.full((self.max_src,), v.pad_id, dtype=torch.long)
        src[0] = v.bos_id
        src[1 : 1 + L] = content
        src[1 + L] = v.eos_id

        tgt = torch.full((self.max_tgt,), v.pad_id, dtype=torch.long)
        tgt[0] = v.bos_id
        tgt[1 : 1 + L] = torch.flip(content, dims=[0])
        tgt[1 + L] = v.eos_id

        return src, tgt


def make_decoder_inputs_and_labels(tgt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shift right: decoder input = tgt[:, :-1], labels = tgt[:, 1:]."""
    return tgt[:, :-1].contiguous(), tgt[:, 1:].contiguous()


def build_dataloaders(
    vocab: Vocab,
    batch_size: int = 64,
    train_size: int = 10_000,
    val_size: int = 1_000,
    min_len: int = 5,
    max_len: int = 10,
    train_seed: int = 0,
    val_seed: int = 1,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = ReverseDataset(vocab, min_len, max_len, train_size, seed=train_seed)
    val_ds = ReverseDataset(vocab, min_len, max_len, val_size, seed=val_seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, drop_last=False)
    return train_loader, val_loader


if __name__ == "__main__":
    torch.manual_seed(0)

    vocab = Vocab(n_content=16)
    ds = ReverseDataset(vocab=vocab, min_len=5, max_len=10, num_examples=5, seed=42)

    print(f"Vocab size = {vocab.size}  (PAD={vocab.pad_id}, BOS={vocab.bos_id}, "
          f"EOS={vocab.eos_id}, content range = [{vocab.content_start}, "
          f"{vocab.content_end}))")
    print(f"Max src len = {ds.max_src}, max tgt len = {ds.max_tgt}\n")

    for i in range(3):
        src, tgt = ds[i]
        print(f"Example {i}:\n  src: {src.tolist()}\n  tgt: {tgt.tolist()}")

    src, tgt = ds[0]
    assert src.shape == (ds.max_src,) and tgt.shape == (ds.max_tgt,)
    assert src.dtype == torch.long and tgt.dtype == torch.long
    print("\nTest 1 (shapes & dtypes): PASS")

    for idx in range(len(ds)):
        src, tgt = ds[idx]
        assert src[0].item() == vocab.bos_id
        assert tgt[0].item() == vocab.bos_id
        eos_src = (src == vocab.eos_id).nonzero(as_tuple=True)[0]
        eos_tgt = (tgt == vocab.eos_id).nonzero(as_tuple=True)[0]
        assert len(eos_src) == 1 and len(eos_tgt) == 1
        assert (src[eos_src.item() + 1 :] == vocab.pad_id).all()
        assert (tgt[eos_tgt.item() + 1 :] == vocab.pad_id).all()
    print("Test 2 (BOS first, exactly one EOS, PAD after EOS): PASS")

    for idx in range(len(ds)):
        src, tgt = ds[idx]
        eos_src = (src == vocab.eos_id).nonzero(as_tuple=True)[0].item()
        eos_tgt = (tgt == vocab.eos_id).nonzero(as_tuple=True)[0].item()
        src_content = src[1:eos_src]
        tgt_content = tgt[1:eos_tgt]
        assert torch.equal(tgt_content, torch.flip(src_content, dims=[0]))
    print("Test 3 (tgt content = reversed src content): PASS")

    loader = DataLoader(ds, batch_size=4, drop_last=False)
    batch_src, batch_tgt = next(iter(loader))
    assert batch_src.shape == (4, ds.max_src)
    assert batch_tgt.shape == (4, ds.max_tgt)
    print(f"Test 4 (batched shapes): PASS  src={tuple(batch_src.shape)}  tgt={tuple(batch_tgt.shape)}")

    di, dl = make_decoder_inputs_and_labels(batch_tgt)
    assert di.shape == (4, ds.max_tgt - 1)
    assert dl.shape == (4, ds.max_tgt - 1)
    assert (di[:, 0] == vocab.bos_id).all()
    assert torch.equal(di[:, 1:], dl[:, :-1])
    print("Test 5 (teacher-forcing shift): PASS")

    from .transformer import Transformer
    model = Transformer(
        src_vocab_size=vocab.size, tgt_vocab_size=vocab.size,
        d_model=32, n_heads=4, n_layers=2, d_ff=64,
        max_len=64, dropout=0.0, pad_idx=vocab.pad_id,
    )
    model.eval()
    logits = model(batch_src, di)
    assert logits.shape == (4, ds.max_tgt - 1, vocab.size)
    print(f"Test 6 (model forward on real batch): PASS  logits={tuple(logits.shape)}")

    print("\nAll Step 9 tests passed.")
