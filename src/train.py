"""
Baseline ST-GCN training on clean Fit3D.

Usage:
  python -m src.train                     # train clean baseline
  python -m src.train --epochs 80
  python -m src.train --eval_only         # skip training, load best, report test acc

Outputs:
  checkpoints/stgcn_clean_best.pth        # best val accuracy
  checkpoints/stgcn_clean_last.pth        # last epoch
  checkpoints/train_log.json              # per-epoch loss/acc history
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data.dataset import Fit3DDataset   
from src.models.stgcn import Model


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loaders(batch_size=8, num_workers=2, root_dir="data/processed"):
    train_ds = Fit3DDataset(root_dir, split="train", training=True)
    val_ds   = Fit3DDataset(root_dir, split="val",   training=False)
    test_ds  = Fit3DDataset(root_dir, split="test",  training=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers)
    return train_loader, val_loader, test_loader


def build_model(num_class, device):
    graph_args = {"layout": "ntu-rgb+d", "strategy": "spatial"}
    model = Model(
        in_channels=2,
        num_class=num_class,
        graph_args=graph_args,
        edge_importance_weighting=True,
    ).to(device)
    return model


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, total_correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs("checkpoints", exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader, test_loader = make_loaders(args.batch_size)
    num_class = len(json.load(open("data/processed/label_map.json")))
    print(f"Classes: {num_class}")
    print(f"Train: {len(train_loader.dataset)}  Val: {len(val_loader.dataset)}  Test: {len(test_loader.dataset)}")

    model = build_model(num_class, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val = -1.0
    history = []

    if not args.eval_only:
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
            va_loss, va_acc = run_epoch(model, val_loader,   criterion, device, None)
            scheduler.step()

            history.append({
                "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                "val_loss": va_loss, "val_acc": va_acc, "lr": scheduler.get_last_lr()[0],
            })
            improved = ""
            if va_acc > best_val:
                best_val = va_acc
                torch.save(model.state_dict(), f"checkpoints/stgcn_clean_best_s{args.seed}.pth")
                improved = "  *best*"
            torch.save(model.state_dict(), f"checkpoints/stgcn_clean_last_s{args.seed}.pth")
            print(f"ep {epoch:3d}/{args.epochs} | "
                  f"tr_loss {tr_loss:.3f} tr_acc {tr_acc:.3f} | "
                  f"va_loss {va_loss:.3f} va_acc {va_acc:.3f} | "
                  f"{time.time()-t0:.1f}s{improved}")

        with open(f"checkpoints/train_log_s{args.seed}.json", "w") as f:
            json.dump(history, f, indent=2)
        print(f"\nBest val acc: {best_val:.4f}")

    # --- final test evaluation with best checkpoint ---
    model.load_state_dict(torch.load(f"checkpoints/stgcn_clean_best_s{args.seed}.pth", map_location=device))
    te_loss, te_acc = run_epoch(model, test_loader, criterion, device, None)
    print(f"\nFINAL TEST (clean): acc {te_acc:.4f}  loss {te_loss:.4f}")


if __name__ == "__main__":
    main()