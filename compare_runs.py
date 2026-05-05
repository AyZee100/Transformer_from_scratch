"""Aggregate history.json from each run and produce a comparison table + plots.

    python compare_runs.py
    python compare_runs.py --runs baseline single_head small_model deep
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_history(run_dir: Path) -> list[dict]:
    with open(run_dir / "history.json", "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument("--out", default="presentation/figures")
    args = parser.parse_args()

    runs_root = Path("experiments/runs")
    if args.runs is None:
        run_names = sorted(p.name for p in runs_root.iterdir() if (p / "history.json").exists())
    else:
        run_names = args.runs

    if not run_names:
        print("No runs found. Run train.py on at least one config first.")
        return

    histories = {name: load_history(runs_root / name) for name in run_names}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in run_names:
        last = histories[name][-1]
        best_seq = max(h["val_seq_acc"] for h in histories[name])
        rows.append({
            "run": name,
            "epochs": last["epoch"],
            "final_train_loss": round(last["train_loss"], 4),
            "final_val_loss": round(last["val_loss"], 4),
            "final_val_token_acc": round(last["val_token_acc"], 4),
            "final_val_seq_acc": round(last["val_seq_acc"], 4),
            "best_val_seq_acc": round(best_seq, 4),
            "wall_sec": round(last["wall_sec"], 1),
        })

    cols = list(rows[0].keys())
    widths = {c: max(len(c), max(len(str(r[c])) for r in rows)) for c in cols}
    line = "  ".join(c.ljust(widths[c]) for c in cols)
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))

    csv_path = out / "compare_table.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {csv_path}")

    plt.figure(figsize=(9, 5))
    for name in run_names:
        epochs = [h["epoch"] for h in histories[name]]
        seq = [h["val_seq_acc"] for h in histories[name]]
        plt.plot(epochs, seq, marker="o", label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Validation sequence accuracy")
    plt.title("Reverse-task: validation sequence accuracy by run")
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    p1 = out / "compare_seq_acc.png"
    plt.savefig(p1, dpi=150)
    plt.close()
    print(f"Saved: {p1}")

    plt.figure(figsize=(9, 5))
    for name in run_names:
        epochs = [h["epoch"] for h in histories[name]]
        loss = [h["val_loss"] for h in histories[name]]
        plt.plot(epochs, loss, marker="o", label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Validation cross-entropy loss")
    plt.title("Reverse-task: validation loss by run")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    p2 = out / "compare_val_loss.png"
    plt.savefig(p2, dpi=150)
    plt.close()
    print(f"Saved: {p2}")


if __name__ == "__main__":
    main()
