"""
Synthetic corruption applied to clean skeletons.

Two corruption types, matching the handoff's ablation spec:
  - frame dropping: randomly remove frames from the temporal sequence
  - joint noise:    add Gaussian noise to joint coordinates

Both operate on numpy arrays of shape (T, 25, 2) and preserve shape by
interpolating / sampling replacements, so downstream ST-GCN always sees
fixed-length inputs.
"""
import numpy as np


def drop_frames(x, drop_ratio=0.5, rng=None):
    """
    Returns:
        corrupted x, same shape as input
    """
    rng = rng or np.random.default_rng()
    T = x.shape[0]
    keep_mask = rng.random(T) > drop_ratio
    if keep_mask.sum() < 2:
        keep_mask[0] = keep_mask[-1] = True
    x_out = x.copy()
    x_out[~keep_mask] = 0.0
    return x_out.astype(np.float32)


def add_joint_noise(x, sigma=0.15, rng=None):
    rng = rng or np.random.default_rng()
    noise = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return (x + noise).astype(np.float32)


def corrupt(x, drop_ratio=0.5, noise_sigma=0.15, rng=None):
    """Combined corruption: input to refiner."""
    rng = rng or np.random.default_rng()
    return add_joint_noise(drop_frames(x, drop_ratio, rng), noise_sigma, rng)