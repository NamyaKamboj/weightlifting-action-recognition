# Extract MediaPipe 33-landmark poses from a video -> JSON (Tasks API).

import json
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

VIDEO_PATH = "assets/test_lift_10s.mp4"          
OUT_PATH   = "assets/test_lift_mediapipe.json"
MODEL_PATH = "assets/models/pose_landmarker_lite.task"  

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = vision.PoseLandmarker.create_from_options(options)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video: {total} frames @ {fps:.1f} fps", flush=True)

frames = []
frame_idx = 0

while True:
    ok, bgr = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int(frame_idx * 1000 / fps)
    result = landmarker.detect_for_video(mp_img, timestamp_ms)

    if result.pose_landmarks:
        lms = [[lm.x, lm.y, lm.z, lm.visibility]
               for lm in result.pose_landmarks[0]]
    else:
        lms = [[0.0, 0.0, 0.0, 0.0]] * 33
    frames.append(lms)
    frame_idx += 1

    if frame_idx % 30 == 0:
        print(f"  processed {frame_idx}/{total} frames...", flush=True)

cap.release()
landmarker.close()

json.dump({"fps": fps, "landmarks": frames}, open(OUT_PATH, "w"))
print(f"\nWrote {OUT_PATH} — {len(frames)} frames at {fps:.1f} fps")