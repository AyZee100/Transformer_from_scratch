"""Load a trained checkpoint and produce attention heatmaps + sample predictions.

    python visualize.py
    python visualize.py --runs baseline single_head
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import torch

from src.data import ReverseDataset, Vocab
from src.transformer import Transformer


def load_model_from_ckpt(ckpt_path: Path):
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    v = ckpt["vocab"]
    vocab = Vocab(
        pad_id=v["pad_id"], bos_id=v["bos_id"], eos_id=v["eos_id"],
        n_content=v["n_content"],
    )
    m = cfg["model"]
    model = Transformer(
        src_vocab_size=vocab.size,
        tgt_vocab_size=vocab.size,
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        n_layers=m["n_layers"],
        d_ff=m["d_ff"],
        max_len=64,
        dropout=0.0,
        pad_idx=vocab.pad_id,
        share_embeddings=m["share_embeddings"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, vocab, cfg


def token_label(t: int, vocab: Vocab) -> str:
    if t == vocab.pad_id: return "P"
    if t == vocab.bos_id: return "<"
    if t == vocab.eos_id: return ">"
    return str(t)


def tokens_to_str(tokens: List[int], vocab: Vocab) -> str:
    return " ".join(token_label(int(t), vocab) for t in tokens)


def trim_to_eos(tokens: List[int], vocab: Vocab) -> List[int]:
    out = []
    for t in tokens:
        out.append(t)
        if t == vocab.eos_id:
            break
    return out


@torch.no_grad()
def run_with_attention(model: Transformer, src: torch.Tensor, tgt_input: torch.Tensor):
    _ = model(src, tgt_input)
    enc_self = [layer.self_attn.last_attn_weights for layer in model.encoder.layers]
    dec_self = [layer.self_attn.last_attn_weights for layer in model.decoder.layers]
    dec_cross = [layer.cross_attn.last_attn_weights for layer in model.decoder.layers]
    return enc_self, dec_self, dec_cross


def plot_attention_grid(
    attn_per_layer: List[torch.Tensor],
    q_labels: List[str],
    k_labels: List[str],
    title: str,
    save_path: Path,
):
    n_layers = len(attn_per_layer)
    n_heads = attn_per_layer[0].shape[1]

    cell_w = max(2.0, 0.25 * len(k_labels))
    cell_h = max(2.0, 0.25 * len(q_labels))
    fig, axes = plt.subplots(
        n_layers, n_heads,
        figsize=(cell_w * n_heads, cell_h * n_layers),
        squeeze=False,
    )

    for li in range(n_layers):
        a = attn_per_layer[li][0].cpu().numpy()
        for hi in range(n_heads):
            ax = axes[li][hi]
            im = ax.imshow(a[hi], cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
            ax.set_title(f"L{li+1} H{hi+1}", fontsize=9)
            ax.set_xticks(range(len(k_labels)))
            ax.set_xticklabels(k_labels, fontsize=7)
            ax.set_yticks(range(len(q_labels)))
            ax.set_yticklabels(q_labels, fontsize=7)
            if li == n_layers - 1:
                ax.set_xlabel("key (encoder pos)" if "cross" in title.lower() else "key (pos)", fontsize=8)
            if hi == 0:
                ax.set_ylabel("query (decoder pos)" if "cross" in title.lower() else "query (pos)", fontsize=8)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="attention")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def visualize_run(run_name: str, out_dir: Path, example_idx: int, n_predictions: int = 5):
    ckpt_path = Path("experiments/runs") / run_name / "best.pt"
    if not ckpt_path.exists():
        print(f"[skip] {run_name}: no checkpoint at {ckpt_path}")
        return

    print(f"\n=== {run_name} ===")
    model, vocab, cfg = load_model_from_ckpt(ckpt_path)

    d = cfg["data"]
    val_ds = ReverseDataset(
        vocab=vocab, min_len=d["min_len"], max_len=d["max_len"],
        num_examples=max(d["val_size"], example_idx + 1),
        seed=d["val_seed"],
    )
    src, tgt = val_ds[example_idx]

    src_b = src.unsqueeze(0)
    tgt_b = tgt.unsqueeze(0)
    tgt_input = tgt_b[:, :-1]

    src_tokens = trim_to_eos(src.tolist(), vocab)
    tgt_tokens = trim_to_eos(tgt.tolist(), vocab)
    src_len = len(src_tokens)
    tgt_q_len = len(tgt_tokens) - 1

    src_labels = [token_label(t, vocab) for t in src_tokens]
    tgt_input_tokens = tgt.tolist()[:tgt_q_len]
    tgt_input_labels = [token_label(t, vocab) for t in tgt_input_tokens]

    enc_self, dec_self, dec_cross = run_with_attention(model, src_b, tgt_input)

    enc_self_trim = [a[:, :, :src_len, :src_len] for a in enc_self]
    dec_cross_trim = [a[:, :, :tgt_q_len, :src_len] for a in dec_cross]

    plot_attention_grid(
        attn_per_layer=dec_cross_trim,
        q_labels=tgt_input_labels,
        k_labels=src_labels,
        title=f"Decoder cross-attention — {run_name}",
        save_path=out_dir / f"attention_cross_{run_name}.png",
    )
    print(f"saved: attention_cross_{run_name}.png")

    plot_attention_grid(
        attn_per_layer=enc_self_trim,
        q_labels=src_labels,
        k_labels=src_labels,
        title=f"Encoder self-attention — {run_name}",
        save_path=out_dir / f"attention_self_encoder_{run_name}.png",
    )
    print(f"saved: attention_self_encoder_{run_name}.png")

    lines = [f"# Predictions from run '{run_name}'  (greedy decode)\n"]
    for i in range(n_predictions):
        s, t = val_ds[i]
        gen = model.greedy_decode(
            s.unsqueeze(0), bos_idx=vocab.bos_id, eos_idx=vocab.eos_id,
            max_len=t.size(0),
        )[0]
        s_str = tokens_to_str(trim_to_eos(s.tolist(), vocab), vocab)
        t_str = tokens_to_str(trim_to_eos(t.tolist(), vocab), vocab)
        g_str = tokens_to_str(trim_to_eos(gen.tolist(), vocab), vocab)
        gt_content = trim_to_eos(t.tolist(), vocab)[1:-1]
        gen_content = trim_to_eos(gen.tolist(), vocab)[1:-1]
        ok = "OK " if gen_content == gt_content else "BAD"
        lines.append(f"[{ok}] src={s_str}\n      tgt={t_str}\n      out={g_str}\n")

    pred_path = out_dir / f"predictions_{run_name}.txt"
    pred_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved: {pred_path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument("--example_idx", type=int, default=3)
    parser.add_argument("--n_predictions", type=int, default=5)
    parser.add_argument("--out", default="presentation/figures")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.runs is None:
        runs_root = Path("experiments/runs")
        candidates = ["baseline", "single_head"]
        runs = [r for r in candidates if (runs_root / r / "best.pt").exists()]
        if not runs:
            runs = sorted(p.name for p in runs_root.iterdir() if (p / "best.pt").exists())
    else:
        runs = args.runs

    if not runs:
        print("No runs with checkpoints found.")
        return

    print(f"Visualizing runs: {runs}")
    for r in runs:
        visualize_run(
            run_name=r, out_dir=out_dir,
            example_idx=args.example_idx,
            n_predictions=args.n_predictions,
        )


if __name__ == "__main__":
    main()
