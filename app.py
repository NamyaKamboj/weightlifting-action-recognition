import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import streamlit as st

from src.data.corruption import corrupt
from src.models.stgcn import Model as STGCNModel
from src.refine import TemporalRefiner

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CKPT_DIR = "checkpoints"
SEED = 0
LABEL_MAP = json.load(open("data/processed/label_map.json"))
NUM_CLASS = len(LABEL_MAP)
IDX_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
TARGET_T = 100
PHASES = [
    ("Setup",    0,  20),
    ("Pull",    20,  40),
    ("Turnover",40,  55),
    ("Catch",   55,  70),
    ("Recovery",70, 100),
]
PHASE_COLORS = ["#6baed6", "#74c476", "#fd8d3c", "#e377c2", "#9467bd"]

st.set_page_config(page_title="Weightlifting AR", layout="wide")

# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models(ckpt_dir: str, seed: int, device_str: str):
    device = torch.device(device_str)
    graph_args = {"layout": "ntu-rgb+d", "strategy": "spatial"}
    stgcn = STGCNModel(
        in_channels=2, num_class=NUM_CLASS,
        graph_args=graph_args, edge_importance_weighting=True,
    ).to(device)
    stgcn.load_state_dict(torch.load(
        f"{ckpt_dir}/stgcn_clean_best_s{seed}.pth", map_location=device))
    stgcn.eval()

    refiner = TemporalRefiner().to(device)
    refiner.load_state_dict(torch.load(
        f"{ckpt_dir}/refiner_best_s{seed}.pth", map_location=device))
    refiner.eval()
    return stgcn, refiner, device


@st.cache_resource
def load_norm_stats():
    stats = np.load("data/processed/train_stats.npz")
    mean = stats["mean"].astype(np.float32).T
    std  = stats["std"].astype(np.float32).T
    return mean, std


device_str = "cuda" if torch.cuda.is_available() else "cpu"
stgcn, refiner, device = load_models(CKPT_DIR, SEED, device_str)
norm_mean, norm_std = load_norm_stats()


# ---------------------------------------------------------------------------
# Inference / parsing
# ---------------------------------------------------------------------------
def parse_skeleton_json(uploaded_file) -> np.ndarray:
    raw = json.load(uploaded_file)
    joints = np.asarray(
        raw["joints3d_25"] if isinstance(raw, dict) else raw,
        dtype=np.float32,
    )
    assert joints.ndim == 3 and joints.shape[1:] == (25, 3), \
        f"Expected (T, 25, 3), got {joints.shape}"

    arr = joints[:, :, :2]
    arr = (arr - norm_mean) / (norm_std + 1e-6)

    T = arr.shape[0]
    if T < TARGET_T:
        pad = np.zeros((TARGET_T - T, 25, 2), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    elif T > TARGET_T:
        start = (T - TARGET_T) // 2
        arr = arr[start:start + TARGET_T]

    return arr.astype(np.float32)


@torch.no_grad()
def predict(arr: np.ndarray, apply_refiner: bool):
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(-1).to(device)
    if apply_refiner:
        ref_in = x.squeeze(-1).permute(0, 2, 3, 1).contiguous()
        refined = refiner(ref_in)
        x = refined.permute(0, 3, 1, 2).unsqueeze(-1).contiguous()
    logits = stgcn(x)
    probs = torch.softmax(logits, dim=1)[0]
    conf, idx = probs.max(dim=0)
    return IDX_TO_LABEL[int(idx)], float(conf)


def denormalize(arr):
    return arr * (norm_std + 1e-6) + norm_mean


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def render_skeleton(frame_xy: np.ndarray, title: str = ""):
    fig, ax = plt.subplots(figsize=(4, 5))
    ax.scatter(frame_xy[:, 0], frame_xy[:, 1], c="red", s=60, zorder=2)
    pad = 0.05
    ax.set_xlim(frame_xy[:, 0].min() - pad, frame_xy[:, 0].max() + pad)
    ax.set_ylim(frame_xy[:, 1].max() + pad, frame_xy[:, 1].min() - pad)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


def render_phase_bar(frame_idx: int):
    fig, ax = plt.subplots(figsize=(8, 0.9))
    for (name, lo, hi), color in zip(PHASES, PHASE_COLORS):
        ax.barh(0, hi - lo, left=lo, height=0.8, color=color,
                edgecolor="white", linewidth=1.5)
        ax.text((lo + hi) / 2, 0, name, ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")
    ax.axvline(frame_idx, color="black", lw=2.5)
    ax.set_xlim(0, TARGET_T)
    ax.set_ylim(-0.6, 0.6)
    ax.axis("off")
    fig.tight_layout()
    return fig


def current_phase(frame_idx: int):
    for name, lo, hi in PHASES:
        if lo <= frame_idx < hi:
            return name
    return PHASES[-1][0]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("Weightlifting Action Recognition")
st.caption("Robust skeleton-based recognition under corruption — CMPT 742")

# ---- Sidebar: mode selector FIRST ----
with st.sidebar:
    st.header("Mode")
    mode = st.radio(
        "Select input",
        ["Skeleton JSON (classifier)", "Video demo (pose extraction)"],
        label_visibility="collapsed",
    )
    st.divider()

    if mode == "Skeleton JSON (classifier)":
        st.header("Input")
        uploaded = st.file_uploader("Upload skeleton JSON", type=["json"])
        st.divider()
        st.header("Controls")
        severity = st.slider("Corruption severity", 0.0, 1.0, 0.0, 0.05)
        st.caption(f"→ drop_ratio = {severity:.2f}, noise_σ = {severity*0.3:.2f}")
    else:
        uploaded = None
        severity = 0.0

    st.divider()
    st.caption(f"Model: seed {SEED} (clean test 62.7% ± 1.1%)")
    st.caption(f"Device: {device_str}")


# ---------------------------------------------------------------------------
# Video demo path
# ---------------------------------------------------------------------------
if mode == "Video demo (pose extraction)":
    st.header("Video Pipeline — Pose Extraction Demo")
    st.caption(
        "MediaPipe pose extraction running on raw video input. "
        "The overlay shows what the pose extractor 'sees' at each frame."
    )

    st.video("assets/test_lift_overlay.mp4")

    st.markdown("### About this demo")
    st.markdown(
        "**What works:** MediaPipe correctly tracks the athlete's body joints across the lift "
        "(green skeleton = detected pose, red dots = joint locations). "
        "This demonstrates the pose-extraction stage of the pipeline functioning on real video."
    )
    st.markdown(
        "**Limitation:** The downstream ST-GCN classifier does not transfer well from "
        "single-camera 2D pose estimates to its training distribution (Fit3D's studio-captured "
        "3D root-relative skeletons). This is a domain gap — see **report §6 (Limitations)** "
        "for discussion and proposed solutions (domain adaptation, fine-tuning)."
    )
    st.info(
        "**The classifier works well on Fit3D skeletons** — switch to "
        "**'Skeleton JSON (classifier)'** in the sidebar to see the full pipeline "
        "with 62.7% test accuracy and the corruption/refiner ablation."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Skeleton JSON classifier path
# ---------------------------------------------------------------------------
if uploaded is None:
    st.info("Upload a skeleton JSON in the sidebar to begin.")
    st.stop()

arr_norm = parse_skeleton_json(uploaded)
arr_viz_clean = denormalize(arr_norm)

rng = np.random.default_rng(0)
arr_corrupt = arr_norm.copy()
if severity > 0:
    arr_corrupt = corrupt(arr_norm, drop_ratio=severity,
                          noise_sigma=severity * 0.3, rng=rng)
arr_viz_corrupt = denormalize(arr_corrupt)

left, right = st.columns([2, 1])

with left:
    st.subheader("Skeleton")
    view_mode = st.radio(
        "View",
        ["Clean (a)", "Corrupted (b)"],
        horizontal=True,
        label_visibility="collapsed",
    )
    arr_show = arr_viz_clean if view_mode.startswith("Clean") else arr_viz_corrupt

    frame_idx = st.slider("Frame", 0, TARGET_T - 1, 0, key="frame_slider")
    st.pyplot(render_skeleton(arr_show[frame_idx],
                              title=f"Frame {frame_idx:03d} — {current_phase(frame_idx)}"))

    st.markdown("**Phase timeline** *(approximate)*")
    st.pyplot(render_phase_bar(frame_idx))

with right:
    st.subheader("Predictions")

    cls_clean, conf_clean = predict(arr_norm, apply_refiner=False)
    cls_corr, conf_corr = predict(arr_corrupt, apply_refiner=False)
    cls_ref, conf_ref = predict(arr_corrupt, apply_refiner=True)

    st.markdown("**(a) Clean → ST-GCN**")
    st.metric(label="Prediction", value=cls_clean, delta=f"{conf_clean:.1%}")

    st.markdown("**(b) Corrupted → ST-GCN**")
    st.metric(label="Prediction", value=cls_corr,
              delta=f"{(conf_corr - conf_clean)*100:+.1f} pp",
              delta_color="inverse")

    st.markdown("**(c) Corrupted → Refiner → ST-GCN**")
    st.metric(label="Prediction", value=cls_ref,
              delta=f"{(conf_ref - conf_corr)*100:+.1f} pp")

    st.divider()
    if severity > 0:
        recovery = (conf_ref - conf_corr) * 100
        st.success(f"Refiner recovered **{recovery:+.1f} pp** confidence")
    else:
        st.info("Slide severity > 0 to see corruption + refiner effect.")