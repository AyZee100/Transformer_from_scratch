"""
Transformer From Scratch — package init.

This package contains a faithful, heavily-commented re-implementation of the
Transformer architecture from Vaswani et al. (2017), "Attention Is All You
Need" (https://arxiv.org/abs/1706.03762).

Module layout (filled in step by step as the project progresses):
    positional_encoding.py  — sinusoidal positional encoding (Step 2)
    attention.py            — scaled dot-product + multi-head attention (Steps 3-4)
    feed_forward.py         — position-wise FFN sublayer (Step 5)
    encoder.py              — encoder layer + stack (Step 6)
    decoder.py              — decoder layer + stack (Step 7)
    transformer.py          — full encoder-decoder model (Step 8)
    data.py                 — dataset + tokenizer for the chosen task (Step 9)
    utils.py                — masks, label smoothing, LR schedule, helpers
"""
