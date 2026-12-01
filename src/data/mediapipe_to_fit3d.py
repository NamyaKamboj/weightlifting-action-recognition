"""src/data/mediapipe_to_fit3d.py"""
import json
import numpy as np

# Fit3D 25-joint -> MediaPipe 33 mapping (H36M + hands/feet extensions)

FIT3D_TO_MEDIAPIPE = {
    # H36M core (0-16)
    0:  [23, 24],          # Root: avg of L/R hip
    1:  24,                # Right Hip
    2:  26,                # Right Knee
    3:  28,                # Right Ankle
    4:  23,                # Left Hip
    5:  25,                # Left Knee
    6:  27,                # Left Ankle
    7:  [11, 12, 23, 24],  # Belly: avg of shoulders + hips
    8:  [11, 12],          # Neck: avg of shoulders
    9:  0,                 # Nose
    10: [7, 8],            # Head: avg of ears
    11: 11,                # Left Shoulder
    12: 13,                # Left Elbow
    13: 15,                # Left Wrist
    14: 12,                # Right Shoulder
    15: 14,                # Right Elbow
    16: 16,                # Right Wrist
    # Extra hands (17-22)
    17: 17,   # Left pinky
    18: 19,   # Left index
    19: 21,   # Left thumb
    20: 18,   # Right pinky
    21: 20,   # Right index
    22: 22,   # Right thumb
    # Extra feet (23-24)
    23: 29,   # Left heel
    24: 30,   # Right heel
}


def remap_frame(mp_landmarks_33):
    """(33, 4) mediapipe -> (25, 3) fit3d-style xyz."""
    arr = np.array(mp_landmarks_33)   # (33, 4)
    out = np.zeros((25, 3), dtype=np.float32)
    for fit_idx, mp_idx in FIT3D_TO_MEDIAPIPE.items():
        if isinstance(mp_idx, list):
            out[fit_idx] = arr[mp_idx, :3].mean(0)
        else:
            out[fit_idx] = arr[mp_idx, :3]
    return out


def normalize_frame(frame_xyz_25):
    """Per-frame: center on hip midpoint, scale by torso height, flip y-up."""
    hip_center = (frame_xyz_25[1] + frame_xyz_25[4]) / 2     # H36M indices
    shoulder_center = (frame_xyz_25[11] + frame_xyz_25[14]) / 2

    scale = np.linalg.norm(shoulder_center - hip_center) + 1e-6
    centered = (frame_xyz_25 - hip_center) / scale
    # centered[:, 1] = -centered[:, 1]    # flip y (image y-down -> y-up)
    return centered


def convert(mp_json_path, out_path):
    d = json.load(open(mp_json_path))
    frames = []
    for f in d["landmarks"]:
        xyz = remap_frame(f)          # (25, 3)
        xyz = normalize_frame(xyz)    # (25, 3) normalized
        frames.append(xyz)
    out = np.stack(frames)            # (T, 25, 3)
    json.dump({"joints3d_25": out.tolist()}, open(out_path, "w"))
    print(f"Wrote {out_path} — shape {out.shape}")


if __name__ == "__main__":
    convert("assets/test_lift_mediapipe.json", "assets/test_lift_fit3d.json")