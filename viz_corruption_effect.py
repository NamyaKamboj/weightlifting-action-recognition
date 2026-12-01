import json, numpy as np, matplotlib.pyplot as plt
from src.data.corruption import corrupt

d = json.load(open('assets/test_lift_fit3d.json'))
arr = np.array(d['joints3d_25'])[:, :, :2]

frame_idx = 70
clean_frame = arr[frame_idx]

# Corrupt the whole sequence, then grab the same frame
rng = np.random.default_rng(0)
arr_corrupt = corrupt(arr, drop_ratio=0.5, noise_sigma=0.15, rng=rng)
corrupt_frame = arr_corrupt[frame_idx]

fig, axes = plt.subplots(1, 2, figsize=(10, 6))
for ax, frame, title in [
    (axes[0], clean_frame, f'Clean (frame {frame_idx})'),
    (axes[1], corrupt_frame, f'Corrupted: 50% drop + σ=0.15 (frame {frame_idx})'),
]:
    ax.scatter(frame[:, 0], frame[:, 1], c='red', s=60)
    ax.invert_yaxis()
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=11)
    ax.axis('off')
plt.tight_layout()
plt.savefig('assets/fig_corruption_visual.png', dpi=150, bbox_inches='tight')