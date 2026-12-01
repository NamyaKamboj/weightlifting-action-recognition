import json, numpy as np, matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

d = json.load(open('assets/test_lift_fit3d.json'))
arr = np.array(d['joints3d_25'])[:, :, :2]

start, end = 200, 400
window = arr[start:end]

fig, ax = plt.subplots(figsize=(4, 6))
xmin, xmax = window[:, :, 0].min() - 0.05, window[:, :, 0].max() + 0.05
ymin, ymax = window[:, :, 1].min() - 0.05, window[:, :, 1].max() + 0.05

def update(frame_idx):
    ax.clear()
    frame = window[frame_idx]
    ax.scatter(frame[:, 0], frame[:, 1], c='red', s=60)
    ax.invert_yaxis()
    ax.set_aspect('equal')
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    ax.axis('off')
    ax.set_title(f'Frame {frame_idx + start}', fontsize=10)

ani = FuncAnimation(fig, update, frames=len(window), interval=30)
ani.save('assets/fig_animation.gif', writer=PillowWriter(fps=20))
print("saved assets/fig_animation.gif")