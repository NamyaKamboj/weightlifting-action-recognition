import streamlit as st
import numpy as np
import json
import torch

from src.data.dataset import Fit3DDataset
from src.data.corruption import corrupt
from src.models.stgcn import Model as STGCNModel
from src.refine import TemporalRefiner

#Config
CKPT_DIR = "checkpoints"
SEED = 0
LABEL_MAP = json.load(open("data/processed/label_map.json"))
NUM_CLASS = len(LABEL_MAP)
IDX_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
TARGET_T = 100

st.set_page_config(page_title="Weightlifting AR", layout="wide")

# cached resources: loaded once, survive every rerun ----------

@st.cache_resource
def load_models(ckpt_dir: str, seed: int, device_str: str):
    device = torch.device(device_str)
    graph_args = {"layout": "ntu-rgb+d", "strategy": "spatial"}
    stgcn = STGCNModel(
        in_channels=2, num_class=NUM_CLASS, graph_args=graph_args, edge_importance_weighting=True,
    ).to(device)
    
    stgcn.load_state_dict(torch.load(f"{ckpt_dir}/stgcn_clean_best_s{seed}.pth", map_location=device))
    stgcn.eval()
    
    refiner = TemporalRefiner().to(device)
    refiner.load_state_dict(torch.load(f"{ckpt_dir}/refiner_best_s{seed}.pth", map_location=device))
    refiner.eval()
    return stgcn, refiner, device

@st.cache_resource
def load_norm_stats():
    #Returns (mean, std) each shaped (V=25, C=2) for broadcasting with (T, V, C).
    
    stats = np.load("data/processed/train_stats.npz")
    mean = stats["mean"].astype(np.float32).T    # (2, 25) -> (25, 2)
    std  = stats["std"].astype(np.float32).T
    return mean, std


device_str = "cuda" if torch.cuda.is_available() else "cpu"
stgcn, refiner, device = load_models(CKPT_DIR, SEED, device_str)
norm_mean, norm_std = load_norm_stats()


# Inference ----------------------------------------------------

def parse_skeleton_json(uploaded_file) -> np.ndarray:
    """joints3d_25 JSON -> normalized (T=100, V=25, C=2) float32 array.Uses the same normalization as Fit3DDataset (per-(V,C) stats)."""
    
    raw = json.load(uploaded_file)
    # accept either a raw list or Fit3D wrapper {"joints3d_25": [...]}
    joints = np.asarray(
        raw["joints3d_25"] if isinstance(raw, dict) else raw,
        dtype=np.float32,
    ) # (T_in, 25, 3)
    assert joints.ndim == 3 and joints.shape[1:] == (25, 3), f"Expected (T, 25, 3), got {joints.shape}"
    
    arr = joints[:, :, :2]          # (T_in, 25, 2)
    arr = (arr - norm_mean) / (norm_std + 1e-6)  # norm BEFORE pad (differs from Fit3DDataset which pads first, only matters for T<100 clips)
    
    #pad/crop to TARGET_T (to match Fit3DDataset padding)
    T = arr.shape[0]
    if T < TARGET_T:
        pad = np.zeros((TARGET_T - T, 25, 2), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    elif T > TARGET_T:
        start = (T - TARGET_T) //2
        arr = arr[start:start + TARGET_T]
    
    return arr.astype(np.float32)

@torch.no_grad()
def predict(arr: np.ndarray, apply_refiner: bool, severity: float):
    # arr: (T=100, 25, 2) normalized numpy -- (class_name, confidence)
    
    if severity > 0:
        rng = np.random.default_rng(0)  #deterministic for demo
        arr = corrupt(arr, drop_ratio=severity, noise_sigma=severity * 0.3, rng=rng)
    
    # (T, V, C) -- (N=1, C, T, V, M=1) for ST-GCN
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(-1).to(device)
    
    if apply_refiner:
        #refiner expects (N, T, V, C) -> returns (N, T, V, C)
        ref_in = x.squeeze(-1).permute(0, 2, 3, 1).contiguous()
        refined = refiner(ref_in)
        x = refined.permute(0, 3, 1, 2).unsqueeze(-1).contiguous()
        
    logits = stgcn(x)
    probs = torch.softmax(logits, dim=1)[0]
    conf, idx = probs.max(dim=0)
    return IDX_TO_LABEL[int(idx)], float(conf)


#----------------
# UI Minimal: stage 2



st.title("Weightlifting Action Recognition")

with st.sidebar:
    st.header("Input")
    uploaded = st.file_uploader("Upload skeleton JSON", type=["json"])
    severity = st.slider("Corruption severity", 0.0, 1.0, 0.0, 0.05)
    apply_refiner = st.toggle("Apply refiner", value=False)

if uploaded is None:
    st.info("Upload a skeleton JSON to begin.")
    st.stop()

arr = parse_skeleton_json(uploaded)
cls, conf = predict(arr, apply_refiner, severity)
st.success(f"**Prediction:** {cls}  ({conf:.1%})")
st.caption(f"Corruption severity: {severity:.2f} | Refiner: {apply_refiner}")


