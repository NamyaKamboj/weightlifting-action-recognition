import os
import glob
import json
import numpy as np
import torch
from torch.utils.data import Dataset


class Fit3DDataset(Dataset):
    """
    Loads .npy files produced by convert_fit3d.py.
    Each file is (T, 25, 2) float32.
    Returns tensor of shape (C=2, T, V=25, M=1) for ST-GCN.

    Normalization policy:
      - Train split computes and caches per-(V, C) mean/std to
        <root_dir>/train_stats.npz
      - Val/test split loads that cache. Never computes its own.
    """

    STATS_FILENAME = "train_stats.npz"

    def __init__(self, root_dir, split, max_frames=100, training=False,
                 normalize=True, mean=None, std=None):
        self.root_dir   = os.path.join(root_dir, split)
        self.parent_dir = root_dir
        self.split      = split
        self.max_frames = max_frames
        self.training   = training

        with open(os.path.join(root_dir, "label_map.json")) as f:
            self.label_map = json.load(f)

        self.samples = []          # list of (path, label)
        for fp in sorted(glob.glob(os.path.join(self.root_dir, "*.npy"))):
            fname = os.path.splitext(os.path.basename(fp))[0]   # "s03_deadlift"
            _, exercise = fname.split("_", 1)
            if exercise in self.label_map:
                self.samples.append((fp, self.label_map[exercise]))

        # ---- normalization ----
        self.normalize = normalize
        if normalize:
            if mean is None or std is None:
                mean, std = self._get_or_compute_stats()
            # (C=2, 1, V=25, 1) — broadcast-safe against (C, T, V, M)
            self.mean = torch.tensor(mean, dtype=torch.float32).view(2, 1, 25, 1)
            self.std  = torch.tensor(std,  dtype=torch.float32).view(2, 1, 25, 1)
        else:
            self.mean = None
            self.std  = None

    # ---------------- helpers ----------------
    def _load(self, path):
        return np.load(path)                                   # (T, 25, 2)

    def _compute_stats(self):
        """Compute per-(V=25, C=2) mean/std over THIS split's samples."""
        sum_   = np.zeros((25, 2), dtype=np.float64)
        sumsq  = np.zeros((25, 2), dtype=np.float64)
        n = 0
        for fp, _ in self.samples:
            a = self._load(fp).astype(np.float64)
            sum_  += a.sum(axis=0)
            sumsq += (a ** 2).sum(axis=0)
            n += a.shape[0]
        mean = sum_ / max(n, 1)
        var  = sumsq / max(n, 1) - mean ** 2
        std  = np.sqrt(np.maximum(var, 1e-6))
        return mean.T, std.T                                    # each (C=2, V=25)

    def _get_or_compute_stats(self):
        stats_path = os.path.join(self.parent_dir, self.STATS_FILENAME)
        if self.split == "train":
            # always recompute on train (cached copy for val/test)
            mean, std = self._compute_stats()
            np.savez(stats_path, mean=mean, std=std)
            return mean, std
        else:
            if not os.path.exists(stats_path):
                raise FileNotFoundError(
                    f"{stats_path} not found. Instantiate Fit3DDataset with "
                    f"split='train' at least once before val/test."
                )
            d = np.load(stats_path)
            return d["mean"], d["std"]

    def _pad_or_crop(self, arr):
        T = arr.shape[0]
        if T >= self.max_frames:
            if self.training:
                start = np.random.randint(0, T - self.max_frames + 1)
                return arr[start:start + self.max_frames]
            start = (T - self.max_frames) // 2
            return arr[start:start + self.max_frames]
        pad = np.zeros((self.max_frames - T, 25, 2), dtype=arr.dtype)
        return np.concatenate([arr, pad], axis=0)

    # ---------------- Dataset API ----------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        arr = self._load(path)                     # (T, 25, 2)
        arr = self._pad_or_crop(arr)               # (max_frames, 25, 2)
        arr = arr.transpose(2, 0, 1)               # (2, T, 25)
        arr = torch.from_numpy(arr).float().unsqueeze(-1)   # (2, T, 25, 1)

        if self.normalize:
            arr = (arr - self.mean) / (self.std + 1e-6)

        return arr, label


# ---------------- quick sanity test ----------------
if __name__ == "__main__":
    print("== train ==")
    ds_tr = Fit3DDataset("data/processed", "train", max_frames=100, training=False)
    print(f"#train samples: {len(ds_tr)}")
    x, y = ds_tr[0]
    print(f"sample shape: {tuple(x.shape)}   label: {y} ({list(ds_tr.label_map.keys())[y]})")
    print(f"x min/max: {x.min().item():.3f}/{x.max().item():.3f}")

    print("\n== val (must reuse train stats) ==")
    ds_va = Fit3DDataset("data/processed", "val", max_frames=100, training=False)
    print(f"#val samples: {len(ds_va)}")
    x, y = ds_va[0]
    print(f"sample shape: {tuple(x.shape)}")
    print(f"x min/max: {x.min().item():.3f}/{x.max().item():.3f}")

    print("\n== test ==")
    ds_te = Fit3DDataset("data/processed", "test", max_frames=100, training=False)
    print(f"#test samples: {len(ds_te)}")
    x, y = ds_te[0]
    print(f"x min/max: {x.min().item():.3f}/{x.max().item():.3f}")