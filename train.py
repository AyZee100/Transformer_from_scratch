"""Train a Transformer on the reverse-sequence task from a YAML config.

    python train.py --config experiments/configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data import (
    Vocab,
    build_dataloaders,
    make_decoder_inputs_and_labels,
)
from src.transformer import Transformer
from src.utils import count_parameters, noam_lr_lambda


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: Transformer, loader, vocab: Vocab, criterion: nn.Module, device: str):
    """Returns dict with val_loss, val_token_acc, val_seq_acc (greedy)."""
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    correct_seqs = 0
    total_seqs = 0

    for src, tgt in loader:
        src = src.to(device)
        tgt = tgt.to(device)

        di, dl = make_decoder_inputs_and_labels(tgt)
        logits = model(src, di)
        loss = criterion(logits.reshape(-1, logits.size(-1)), dl.reshape(-1))

        non_pad = (dl != vocab.pad_id)
        n_tok = non_pad.sum().item()
        total_loss += loss.item() * n_tok
        total_tokens += n_tok

        preds = logits.argmax(dim=-1)
        correct_tokens += ((preds == dl) & non_pad).sum().item()

        gen = model.greedy_decode(
            src, bos_idx=vocab.bos_id, eos_idx=vocab.eos_id, max_len=tgt.size(1),
        )

        for b in range(src.size(0)):
            tgt_row = tgt[b].tolist()
            try:
                tgt_eos = tgt_row.index(vocab.eos_id)
            except ValueError:
                tgt_eos = len(tgt_row)
            gt_content = tgt_row[1:tgt_eos]

            gen_row = gen[b].tolist()
            try:
                gen_eos = gen_row.index(vocab.eos_id)
            except ValueError:
                gen_eos = len(gen_row)
            gen_content = gen_row[1:gen_eos]

            if gen_content == gt_content:
                correct_seqs += 1
            total_seqs += 1

    model.train()
    return {
        "val_loss": total_loss / max(total_tokens, 1),
        "val_token_acc": correct_tokens / max(total_tokens, 1),
        "val_seq_acc": correct_seqs / max(total_seqs, 1),
    }


def train(cfg_path: str) -> None:
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    run_name = cfg["run_name"]

    out_dir = Path("experiments/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    seed_everything(cfg["train"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[run={run_name}] device={device}")

    d = cfg["data"]
    vocab = Vocab(n_content=d["n_content"])
    train_loader, val_loader = build_dataloaders(
        vocab=vocab,
        batch_size=d["batch_size"],
        train_size=d["train_size"],
        val_size=d["val_size"],
        min_len=d["min_len"],
        max_len=d["max_len"],
        train_seed=d["train_seed"],
        val_seed=d["val_seed"],
        num_workers=d["num_workers"],
    )
    print(f"[data] vocab_size={vocab.size}  "
          f"train_batches={len(train_loader)}  val_batches={len(val_loader)}")

    m = cfg["model"]
    model = Transformer(
        src_vocab_size=vocab.size,
        tgt_vocab_size=vocab.size,
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        n_layers=m["n_layers"],
        d_ff=m["d_ff"],
        max_len=64,
        dropout=m["dropout"],
        pad_idx=vocab.pad_id,
        share_embeddings=m["share_embeddings"],
    ).to(device)
    n_params = count_parameters(model)
    print(f"[model] params={n_params:,}")

    o = cfg["optim"]
    # Adam base lr is 1.0; LambdaLR multiplies by the Noam schedule.
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1.0, betas=tuple(o["betas"]), eps=o["eps"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=noam_lr_lambda(d_model=m["d_model"], warmup_steps=o["warmup_steps"]),
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.pad_id, label_smoothing=o["label_smoothing"],
    )

    tb = SummaryWriter(log_dir=str(out_dir / "tb"))
    log_every = cfg["train"]["log_every"]
    eval_every_epoch = cfg["train"]["eval_every_epoch"]
    grad_clip = o["grad_clip"]

    history = []
    best_val_seq_acc = -1.0
    global_step = 0
    t0 = time.time()

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        epoch_correct = 0

        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg['train']['epochs']}")
        for src, tgt in pbar:
            src = src.to(device)
            tgt = tgt.to(device)

            di, dl = make_decoder_inputs_and_labels(tgt)
            logits = model(src, di)
            loss = criterion(logits.reshape(-1, logits.size(-1)), dl.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1

            with torch.no_grad():
                non_pad = (dl != vocab.pad_id)
                n_tok = non_pad.sum().item()
                epoch_tokens += n_tok
                epoch_loss += loss.item() * n_tok
                preds = logits.argmax(dim=-1)
                epoch_correct += ((preds == dl) & non_pad).sum().item()

            cur_lr = optimizer.param_groups[0]["lr"]
            if global_step % log_every == 0:
                tb.add_scalar("train/loss", loss.item(), global_step)
                tb.add_scalar("train/lr", cur_lr, global_step)
                tb.add_scalar(
                    "train/token_acc",
                    ((preds == dl) & non_pad).sum().item() / max(n_tok, 1),
                    global_step,
                )

            pbar.set_postfix(
                loss=f"{loss.item():.3f}",
                lr=f"{cur_lr:.2e}",
                acc=f"{epoch_correct / max(epoch_tokens, 1):.3f}",
            )

        train_loss = epoch_loss / max(epoch_tokens, 1)
        train_token_acc = epoch_correct / max(epoch_tokens, 1)

        if epoch % eval_every_epoch == 0:
            val = evaluate(model, val_loader, vocab, criterion, device)
            tb.add_scalar("val/loss", val["val_loss"], global_step)
            tb.add_scalar("val/token_acc", val["val_token_acc"], global_step)
            tb.add_scalar("val/seq_acc", val["val_seq_acc"], global_step)

            history.append({
                "epoch": epoch,
                "step": global_step,
                "train_loss": train_loss,
                "train_token_acc": train_token_acc,
                **val,
                "wall_sec": time.time() - t0,
            })

            print(
                f"[epoch {epoch}] train_loss={train_loss:.4f} "
                f"train_token_acc={train_token_acc:.3f}  |  "
                f"val_loss={val['val_loss']:.4f} "
                f"val_token_acc={val['val_token_acc']:.3f} "
                f"val_seq_acc={val['val_seq_acc']:.3f}"
            )

            if val["val_seq_acc"] > best_val_seq_acc:
                best_val_seq_acc = val["val_seq_acc"]
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "step": global_step,
                        "val": val,
                        "config": cfg,
                        "vocab": {
                            "pad_id": vocab.pad_id,
                            "bos_id": vocab.bos_id,
                            "eos_id": vocab.eos_id,
                            "n_content": vocab.n_content,
                            "size": vocab.size,
                        },
                    },
                    out_dir / "best.pt",
                )

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    tb.close()

    print(
        f"\n[done] run={run_name}  best_val_seq_acc={best_val_seq_acc:.3f}  "
        f"params={n_params:,}  wall={time.time() - t0:.1f}s"
    )
    print(f"        artifacts in {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/configs/baseline.yaml",
        help="path to a YAML config file",
    )
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
