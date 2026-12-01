import cv2
import mediapipe as mp
import json
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

VIDEO_IN  = "assets/test_lift_10s.mp4"
VIDEO_OUT = "assets/test_lift_overlay.mp4"
MODEL     = "assets/models/pose_landmarker_lite.task"
MP_JSON   = "assets/test_lift_mediapipe.json"

# MediaPipe body landmark indices — skip face (0-10)
BODY_LANDMARKS = set(range(11, 33))

# MediaPipe's canonical pose connections (edges between joints)
# These are the standard green skeleton lines you see in pose demos
POSE_CONNECTIONS = [
    # Left arm
    (11, 13), (13, 15),      # shoulder -> elbow -> wrist
    # Right arm
    (12, 14), (14, 16),      # shoulder -> elbow -> wrist
    # Left hand
    (15, 17), (15, 19), (15, 21), (17, 19),
    # Right hand
    (16, 18), (16, 20), (16, 22), (18, 20),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32),
]

# Load extracted landmarks
d = json.load(open(MP_JSON))
landmarks_seq = d["landmarks"]

base_options = python.BaseOptions(model_asset_path=MODEL)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
)
landmarker = vision.PoseLandmarker.create_from_options(options)

cap = cv2.VideoCapture(VIDEO_IN)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

frame_idx = 0
while True:
    ok, bgr = cap.read()
    if not ok:
        break
    if frame_idx < len(landmarks_seq):
        lms = landmarks_seq[frame_idx]

        # 1) Draw skeleton lines FIRST (so dots go on top)
        for (i, j) in POSE_CONNECTIONS:
            if i not in BODY_LANDMARKS or j not in BODY_LANDMARKS:
                continue
            x1, y1, _, v1 = lms[i]
            x2, y2, _, v2 = lms[j]
            if v1 > 0.5 and v2 > 0.5:
                cv2.line(bgr,
                         (int(x1 * w), int(y1 * h)),
                         (int(x2 * w), int(y2 * h)),
                         (0, 255, 0), 2)                     # green line

        # 2) Draw joint dots (body only — skip face)
        for i in BODY_LANDMARKS:
            if i >= len(lms):
                continue
            x, y, _, vis = lms[i]
            if vis > 0.5:
                cv2.circle(bgr, (int(x * w), int(y * h)), 6, (0, 0, 255), -1)   # red dot
                cv2.circle(bgr, (int(x * w), int(y * h)), 8, (255, 255, 255), 2) # white outline

    out.write(bgr)
    frame_idx += 1

cap.release()
out.release()
print(f"Wrote {VIDEO_OUT} — {frame_idx} frames")