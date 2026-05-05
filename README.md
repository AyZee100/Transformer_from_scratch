# Transformer From Scratch — "Attention Is All You Need"

A faithful, heavily-commented PyTorch implementation of the original Transformer
architecture from Vaswani et al. (2017), "Attention Is All You Need."

## Goal

This is an academic project. The point is not just to *run* a Transformer — it
is to *understand* every component by building it ourselves. Every class and
function is annotated with comments explaining the intent, the math, and the
shapes that flow through it.

## What's implemented (planned)

1. Project setup and dependencies — **(this step)**
2. Sinusoidal positional encoding
3. Scaled dot-product attention
4. Multi-head attention
5. Position-wise feed-forward sublayer
6. Encoder block + full encoder stack (N layers)
7. Decoder block + full decoder stack (N layers, with masked attention + cross-attention)
8. Full Transformer model (encoder + decoder + final linear/softmax)
9. A training task (toy sequence task or small translation pair)
10. Training loop with logging (loss, accuracy, learning rate, gradients)
11. Hyperparameter sweeps and run comparisons
12. Visualizations: attention maps, loss curves, token probability heatmaps
13. Final 25-minute presentation deck

## Project layout

```
transformer-from-scratch/
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── positional_encoding.py     # Step 2
│   ├── attention.py               # Steps 3 & 4
│   ├── feed_forward.py            # Step 5
│   ├── encoder.py                 # Step 6
│   ├── decoder.py                 # Step 7
│   ├── transformer.py             # Step 8
│   ├── data.py                    # Step 9
│   └── utils.py                   # masking, label smoothing, LR schedule
│
├── train.py                       # Step 10
├── experiments/
│   ├── configs/                   # one YAML per run
│   └── runs/                      # checkpoints + tensorboard logs (gitignored)
│
├── notebooks/
│   └── visualize.ipynb            # Step 12
│
└── presentation/                  # Step 13
    ├── slides.pptx
    └── figures/
```

## Setup (Windows + Python 3.11, CPU training)

This project trains on CPU. The architecture, code, and visualizations are
identical to a GPU run — only the chosen training task is sized to converge
within minutes on CPU. (See Step 9 for the task and Step 11 for the
hyperparameter ranges we sweep.)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Upgrade pip
python -m pip install --upgrade pip

# 3. Install PyTorch (CPU build) and the rest of the dependencies
pip install torch torchvision
pip install -r requirements.txt

# 4. Sanity check — should print torch version and 'device: cpu'
python -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('device:', 'cuda' if torch.cuda.is_available() else 'cpu')"
```

Expected sanity-check output (something like):

```
torch: 2.x.x+cpu
cuda available: False
device: cpu
```

That's correct — `cuda available: False` is the expected outcome on this
machine (Intel Iris Xe integrated graphics, no NVIDIA GPU).

## Reference

Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS.
[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
