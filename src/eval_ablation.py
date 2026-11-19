"""
Three-condition ablation on the held-out test split.

For each seed in {0, 1, 2}:
  (a) Clean      : clean test skeleton              -> ST-GCN
  (b) Corrupted  : corrupted test skeleton          -> ST-GCN
  (c) Refined    : corrupted test skeleton -> Refiner -> ST-GCN

The corruption applied at test time for (b) and (c) is drawn fresh per
sample with a seed derived from (seed, test_index), so the two conditions
see identical corrupted inputs — the only difference is whether the
refiner is inserted.

Outputs:
  results/ablation.json        per-seed + aggregate accuracy
  results/ablation.txt         human-readable table

Usage:
  python -m src.eval_ablation
  python -m src.eval_ablation --drop_ratio 0.2 --noise_sigma 0.02
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import Fit3DDataset
from src.data.corruption import corrupt
from src.models.stgcn import Model
from src.refine import TemporalRefiner


# ----------------------------- dataset wrapper -----------------------------
class CorruptedTestSet(Dataset):
    """
    Wraps Fit3DDataset (test split, normalised). At __getitem__, also
    returns the corrupted version of the same sample so both conditions
    can be evaluated on identical inputs.

    Yields: (clean, corrupted, label)
      clean     : (C=2, T=100, V=25, M=1) tensor — condition (a) input
      corrupted : same shape, same normalisation — conditions (b)/(c) input
      label     : int
    """
    def __init__(self, split="test", drop_ratio=0.2, noise_sigma=0.02, base_seed=0):
        self.base = Fit3DDataset("data/processed", split=split, training=False)
        self.drop_ratio = drop_ratio
        self.noise_sigma = noise_sigma
        self.base_seed = base_seed
        # reuse the base dataset's normalisation stats so corrupted inputs
        # are in the same coordinate frame as the ST-GCN was trained on
        self.mean = self.base.mean
        self.std = self.base.std

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x_clean, label = self.base[idx]                    # (2, T, 25, 1)
        # (C, T, V, M) -> (T, V, C) numpy in normalised space
        arr = x_clean.squeeze(-1).permute(1, 2, 0).numpy() # (T, 25, 2)

        rng = np.random.default_rng(self.base_seed * 1_000_003 + idx)
        arr_c = corrupt(arr, self.drop_ratio, self.noise_sigma, rng)

        # back to (C, T, V, M) tensor
        def to_tensor(a):
            return torch.from_numpy(a.astype(np.float32)).permute(2, 0, 1).unsqueeze(-1)

        return to_tensor(arr), to_tensor(arr_c), label


# ----------------------------- model builders -----------------------------
def build_stgcn(num_class, device):
    graph_args = {"layout": "ntu-rgb+d", "strategy": "spatial"}
    m = Model(
        in_channels=2,
        num_class=num_class,
        graph_args=graph_args,
        edge_importance_weighting=True,
    ).to(device)
    return m


def build_refiner(device):
    return TemporalRefiner().to(device)


# ----------------------------- evaluation -----------------------------
@torch.no_grad()
def evaluate_condition(model, loader, device, refiner=None):
    """
    Runs one condition over the test loader.
    If refiner is None -> evaluates on the clean tensor (condition a).
    If refiner is provided -> evaluates on clean tensor, then the corrupted
    and refined tensors are both evaluated by caller. See main() for the
    cleaner flow.
    """
    model.eval()
    total_correct, total = 0, 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_correct / total


@torch.no_grad()
def run_condition_b(model, loader, device):
    """Corrupted -> ST-GCN."""
    model.eval()
    tc, n = 0, 0
    for _, x_c, y in loader:
        x_c, y = x_c.to(device), y.to(device)
        logits = model(x_c)
        tc += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return tc / n


@torch.no_grad()
def run_condition_c(model, refiner, loader, device):
    """Corrupted -> Refiner -> ST-GCN."""
    model.eval()
    refiner.eval()
    tc, n = 0, 0
    for _, x_c, y in loader:
        x_c, y = x_c.to(device), y.to(device)
        # refiner expects (N, T, V, C); loader gives (N, C, T, V, M)
        N, C, T, V, M = x_c.shape
        ref_in = x_c.squeeze(-1).permute(0, 2, 3, 1).contiguous()   # (N, T, V, C)
        refined = refiner(ref_in)                                    # (N, T, V, C)
        ref_out = refined.permute(0, 3, 1, 2).unsqueeze(-1).contiguous()  # (N, C, T, V, M)
        logits = model(ref_out)
        tc += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return tc / n


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop_ratio", type=float, default=0.2)
    ap.add_argument("--noise_sigma", type=float, default=0.02)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Corruption: drop_ratio={args.drop_ratio}, noise_sigma={args.noise_sigma}\n")

    num_class = len(json.load(open("data/processed/label_map.json")))

    results = {
        "config": {
            "drop_ratio": args.drop_ratio,
            "noise_sigma": args.noise_sigma,
            "num_test": None,
            "num_class": num_class,
        },
        "per_seed": {},
    }

    for seed in args.seeds:
        print(f"===== seed {seed} =====")
        test_ds = CorruptedTestSet(
            split="test",
            drop_ratio=args.drop_ratio,
            noise_sigma=args.noise_sigma,
            base_seed=seed,
        )
        loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        results["config"]["num_test"] = len(test_ds)

        # condition (a) — clean
        stgcn = build_stgcn(num_class, device)
        stgcn.load_state_dict(torch.load(f"checkpoints/stgcn_clean_best_s{seed}.pth",
                                          map_location=device))
        # clean-only loader (no need for corrupted pair)
        clean_loader = DataLoader(
            Fit3DDataset("data/processed", split="test", training=False),
            batch_size=args.batch_size, shuffle=False, num_workers=2,
        )
        acc_a = evaluate_condition(stgcn, clean_loader, device)

        # condition (b) — corrupted
        acc_b = run_condition_b(stgcn, loader, device)

        # condition (c) — corrupted -> refiner -> ST-GCN
        refiner = build_refiner(device)
        refiner.load_state_dict(torch.load(f"checkpoints/refiner_best_s{seed}.pth",
                                            map_location=device))
        acc_c = run_condition_c(stgcn, refiner, loader, device)

        results["per_seed"][seed] = {
            "clean": round(acc_a, 4),
            "corrupted": round(acc_b, 4),
            "refined": round(acc_c, 4),
            "delta_corrupt": round(acc_b - acc_a, 4),
            "delta_recover": round(acc_c - acc_b, 4),
        }
        print(f"  (a) clean      : {acc_a:.4f}")
        print(f"  (b) corrupted  : {acc_b:.4f}   (Δ vs clean: {acc_b - acc_a:+.4f})")
        print(f"  (c) refined    : {acc_c:.4f}   (Δ vs corrupted: {acc_c - acc_b:+.4f})")
        print()

    # aggregate
    def agg(key):
        vals = [results["per_seed"][s][key] for s in args.seeds]
        return float(np.mean(vals)), float(np.std(vals))

    for key in ["clean", "corrupted", "refined", "delta_corrupt", "delta_recover"]:
        m, s = agg(key)
        results.setdefault("aggregate", {})[key] = {"mean": round(m, 4), "std": round(s, 4)}

    # write results
    with open("results/ablation.json", "w") as f:
        json.dump(results, f, indent=2)

    # human-readable table
    lines = []
    lines.append("=" * 72)
    lines.append("ABLATION RESULTS  (test split: s09, s10, s11 / 84 samples)")
    lines.append("=" * 72)
    lines.append(f"Corruption: drop_ratio={args.drop_ratio}, noise_sigma={args.noise_sigma}")
    lines.append("")
    lines.append(f"{'Condition':<38s} {'Mean Acc':>10s}  {'±Std':>8s}")
    lines.append("-" * 72)
    for label, key in [
        ("(a) Clean + ST-GCN", "clean"),
        ("(b) Corrupted + ST-GCN", "corrupted"),
        ("(c) Corrupted → Refine → ST-GCN", "refined"),
    ]:
        m = results["aggregate"][key]["mean"]
        s = results["aggregate"][key]["std"]
        lines.append(f"{label:<38s} {m:>10.4f}  {s:>7.4f}")
    lines.append("")
    lines.append("Deltas (aggregate mean across seeds):")
    dc = results["aggregate"]["delta_corrupt"]
    dr = results["aggregate"]["delta_recover"]
    lines.append(f"  Corruption damage (b - a):   {dc['mean']:+.4f} ± {dc['std']:.4f}")
    lines.append(f"  Refiner recovery (c - b):    {dr['mean']:+.4f} ± {dr['std']:.4f}")
    lines.append("=" * 72)

    text = "\n".join(lines)
    with open("results/ablation.txt", "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()