"""
Temporal refinement module + training/eval harness.

Architecture: small bidirectional GRU over the temporal axis, per-joint.
Input:  corrupted (T, 25, 2)
Output: refined   (T, 25, 2)
Trained with MSE against clean target.

Usage:
  python -m src.refine --epochs 80 --seed 0    # train refiner for seed 0
  python -m src.refine --eval --seed 0         # report refiner MSE on val
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import Fit3DDataset
from src.data.corruption import corrupt


class RefineDataset(Dataset):
    """
    Wraps Fit3DDataset. For each clean sample, generates a corrupted pair.
    y = clean skeleton, x = corrupted skeleton. Both shape (T, V, C).
    """
    def __init__(self, split, drop_ratio=0.2, noise_sigma=0.02, seed=0):
        self.base = Fit3DDataset("data/processed", split=split, training=False)
        self.drop_ratio = drop_ratio
        self.noise_sigma = noise_sigma
        self.seed = seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x_clean, _ = self.base[idx]                              # (C, T, V, M)
        clean = x_clean.squeeze(-1).permute(1, 2, 0).numpy()     # (T, V, C)
        rng = np.random.default_rng(self.seed * 1_000_003 + idx) # unique per (seed, idx)
        corrupt_arr = corrupt(clean, self.drop_ratio, self.noise_sigma, rng)
        return (torch.from_numpy(corrupt_arr),
                torch.from_numpy(clean))


class TemporalRefiner(nn.Module):
    """
    Per-joint bidirectional GRU. Each joint's (T, 2) sequence is
    processed independently, so joint structure is preserved and the
    refiner only fixes temporal discontinuities.
    """
    def __init__(self, in_dim=2, hidden=32, num_layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            in_dim, hidden, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.head = nn.Linear(hidden * 2, in_dim)

    def forward(self, x):
        # x: (N, T, V, C) -> (N*V, T, C)
        N, T, V, C = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(N * V, T, C)
        h, _ = self.gru(x)                    # (N*V, T, 2*hidden)
        y = self.head(h)                      # (N*V, T, C)
        y = y.view(N, V, T, C).permute(0, 2, 1, 3).contiguous()
        return y


def build_model(device):
    return TemporalRefiner().to(device)


def train_refiner(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs("checkpoints", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  Seed: {args.seed}")

    tr_ds = RefineDataset("train", args.drop_ratio, args.noise_sigma, seed=args.seed)
    va_ds = RefineDataset("val",   args.drop_ratio, args.noise_sigma, seed=args.seed + 1)
    tr = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
    va = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(device)
    optim_ = optim.Adam(model.parameters(), lr=args.lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(optim_, T_max=args.epochs)
    crit = nn.MSELoss()

    best_val = float("inf")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, n = 0.0, 0
        for xc, yc in tr:
            xc, yc = xc.to(device), yc.to(device)
            optim_.zero_grad()
            loss = crit(model(xc), yc)
            loss.backward()
            optim_.step()
            tr_loss += loss.item() * xc.size(0)
            n += xc.size(0)
        sched.step()

        model.eval()
        va_loss, vn = 0.0, 0
        with torch.no_grad():
            for xc, yc in va:
                xc, yc = xc.to(device), yc.to(device)
                va_loss += crit(model(xc), yc).item() * xc.size(0)
                vn += xc.size(0)
        va_loss /= vn

        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), f"checkpoints/refiner_best_s{args.seed}.pth")
            marker = "  *best*"
        else:
            marker = ""
        print(f"ep {ep:3d}/{args.epochs} | tr_mse {tr_loss/n:.6f} va_mse {va_loss:.6f} | {time.time()-t0:.1f}s{marker}")

    print(f"\nBest val MSE: {best_val:.6f}")


def eval_refiner(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = build_model(device)
    m.load_state_dict(torch.load(f"checkpoints/refiner_best_s{args.seed}.pth", map_location=device))
    m.eval()
    va = DataLoader(RefineDataset("val", args.drop_ratio, args.noise_sigma, seed=args.seed + 1),
                    batch_size=args.batch_size, shuffle=False)
    crit = nn.MSELoss()
    tot, n = 0.0, 0
    with torch.no_grad():
        for xc, yc in va:
            xc, yc = xc.to(device), yc.to(device)
            tot += crit(m(xc), yc).item() * xc.size(0)
            n += xc.size(0)
    print(f"Refiner val MSE (seed {args.seed}): {tot/n:.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--drop_ratio", type=float, default=0.2)
    ap.add_argument("--noise_sigma", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()

    if args.eval:
        eval_refiner(args)
    else:
        train_refiner(args)


if __name__ == "__main__":
    main()