import cv2
import time
import joblib
import numpy as np
import pandas as pd
import mediapipe as mp
import sys
import os
from collections import deque

from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarkerOptions

# Add parent directory to path to import models
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import POSE_HEAVY_PATH

# =========================
# CONFIG
# =========================
RF_MODEL_PATH = "/Users/zesanrahim/dev/196/rf_mma.pkl"   # <-- path to your saved RF model
POSE_TASK_PATH = POSE_qqHEAVY_PATH
WINDOW_SIZE = 15               # must match what you used during training
CAMERA_INDEX = 0               # default webcam

EPS = 1e-8

# MediaPipe pose landmark indices (full body, 33 landmarks)
JOINT_IDX = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

_last_ts = None


def timestamp_ms():
    """Monotonic timestamp for MediaPipe VIDEO mode."""
    global _last_ts
    now = int(time.monotonic() * 1000)
    if _last_ts is None or now > _last_ts:
        _last_ts = now
    else:
        _last_ts += 1
    return _last_ts


# =========================
# GEOMETRY HELPERS
# =========================
def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """
    Angle at b formed by a-b-c for each frame.
    a, b, c: T×3 arrays.
    Returns T array of angles in degrees.
    """
    ba = a - b
    bc = c - b
    num = np.sum(ba * bc, axis=1)
    den = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    cos = np.clip(num / (den + EPS), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def speeds(arr: np.ndarray) -> np.ndarray:
    """Per-frame speed magnitudes for arr (T×3). Returns length T-1 array."""
    v = arr[1:] - arr[:-1]
    return np.linalg.norm(v, axis=1)


def path_len(arr: np.ndarray) -> float:
    """Sum of step lengths along a trajectory."""
    return float(np.linalg.norm(arr[1:] - arr[:-1], axis=1).sum())


def displacement(arr: np.ndarray) -> float:
    """Straight-line distance between first and last positions."""
    return float(np.linalg.norm(arr[-1] - arr[0]))


# =========================
# FEATURE EXTRACTION (MATCHES TRAINING STYLE)
# =========================
def build_features_from_window(window_lms, feature_cols):
    """
    window_lms: list of WINDOW_SIZE frames; each frame is a list of 33 mediapipe landmarks.
    Returns: pandas DataFrame with a single row containing features in feature_cols order.
    """
    T = len(window_lms)
    if T != WINDOW_SIZE:
        return None

    # --- 1. Build joint trajectories (T×3 arrays) ---
    joints = {}
    for name, idx in JOINT_IDX.items():
        arr = np.array(
            [[lm[idx].x, lm[idx].y, lm[idx].z] for lm in window_lms],
            dtype=float
        )
        joints[name] = arr

    # --- 2. Center at mid-hip, scale by torso length (mid-shoulder to mid-hip) ---
    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0

    # center all joints
    for k in joints:
        joints[k] = joints[k] - mid_hip

    torso_vec = mid_shoulder - mid_hip
    torso_len = np.linalg.norm(torso_vec, axis=1, keepdims=True)
    torso_len[torso_len < EPS] = 1.0

    for k in joints:
        joints[k] = joints[k] / torso_len

    # recompute midpoints & nose after normalization
    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0
    nose = joints["nose"]

    # --- 3. Canonical left/right: flip so right_shoulder.x >= left_shoulder.x at center frame ---
    c = WINDOW_SIZE // 2
    if joints["right_shoulder"][c, 0] < joints["left_shoulder"][c, 0]:
        # flip X
        for k in joints:
            joints[k][:, 0] *= -1.0

        # swap left/right joints so "right_*" is always the striker side
        swap_pairs = [
            ("left_shoulder", "right_shoulder"),
            ("left_elbow", "right_elbow"),
            ("left_wrist", "right_wrist"),
            ("left_hip", "right_hip"),
            ("left_knee", "right_knee"),
            ("left_ankle", "right_ankle"),
            ("left_foot_index", "right_foot_index"),
        ]
        for a, b in swap_pairs:
            tmp = joints[a].copy()
            joints[a] = joints[b]
            joints[b] = tmp

    # aliases
    W_R = joints["right_wrist"]
    W_L = joints["left_wrist"]
    E_R = joints["right_elbow"]
    S_R = joints["right_shoulder"]
    H_R = joints["right_hip"]
    K_R = joints["right_knee"]
    A_R = joints["right_ankle"]
    F_R = joints["right_foot_index"]

    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0
    nose = joints["nose"]

    # --- 4. Static features at center frame ---
    wrist_r_head_dist = float(np.linalg.norm(W_R[c] - nose[c]))
    wrist_r_midshoulder_dist = float(np.linalg.norm(W_R[c] - mid_shoulder[c]))
    wrist_l_head_dist = float(np.linalg.norm(W_L[c] - nose[c]))
    guard_sym_ratio = wrist_l_head_dist / (wrist_r_head_dist + EPS)

    elbow_angles = angle(S_R, E_R, W_R)
    shoulder_angles = angle(H_R, S_R, W_R)
    hip_angles = angle(mid_shoulder, H_R, K_R)
    knee_angles = angle(H_R, K_R, A_R)
    trunk_angles = angle(mid_hip, mid_shoulder, nose)

    elbow_r_angle_center = float(elbow_angles[c])
    shoulder_r_angle_center = float(shoulder_angles[c])
    hip_r_angle_center = float(hip_angles[c])
    knee_r_angle_center = float(knee_angles[c])
    trunk_angle_center = float(trunk_angles[c])

    # --- 5. Wrist motion ---
    wrist_speeds = speeds(W_R)
    wrist_r_speed_mean = float(wrist_speeds.mean())
    wrist_r_speed_max = float(wrist_speeds.max())
    wrist_r_range_x = float(W_R[:, 0].max() - W_R[:, 0].min())
    wrist_r_range_y = float(W_R[:, 1].max() - W_R[:, 1].min())

    # --- 6. Elbow & shoulder angular motion ---
    elbow_ang_vel = np.abs(np.diff(elbow_angles))
    shoulder_ang_vel = np.abs(np.diff(shoulder_angles))

    elbow_r_angvel_mean = float(elbow_ang_vel.mean())
    elbow_r_angvel_max = float(elbow_ang_vel.max())
    elbow_r_angle_range = float(elbow_angles.max() - elbow_angles.min())

    shoulder_r_angvel_mean = float(shoulder_ang_vel.mean())
    shoulder_r_angvel_max = float(shoulder_ang_vel.max())
    shoulder_r_angle_range = float(shoulder_angles.max() - shoulder_angles.min())

    # --- 7. Hip & knee angular motion ---
    hip_ang_vel = np.abs(np.diff(hip_angles))
    knee_ang_vel = np.abs(np.diff(knee_angles))

    hip_r_angvel_mean = float(hip_ang_vel.mean())
    hip_r_angvel_max = float(hip_ang_vel.max())
    hip_r_angle_range = float(hip_angles.max() - hip_angles.min())

    knee_r_angvel_mean = float(knee_ang_vel.mean())
    knee_r_angvel_max = float(knee_ang_vel.max())
    knee_r_angle_range = float(knee_angles.max() - knee_angles.min())

    # --- 8. Leg position & motion ---
    knee_r_range_y = float(K_R[:, 1].max() - K_R[:, 1].min())
    foot_r_range_y = float(F_R[:, 1].max() - F_R[:, 1].min())
    foot_r_range_x = float(F_R[:, 0].max() - F_R[:, 0].min())

    foot_speeds = speeds(F_R)
    foot_r_speed_mean = float(foot_speeds.mean())
    foot_r_speed_max = float(foot_speeds.max())

    # --- 9. Trajectory shape ---
    wrist_r_path_len = float(path_len(W_R))
    wrist_r_displacement = float(displacement(W_R))
    wrist_r_straightness = wrist_r_displacement / (wrist_r_path_len + EPS)

    foot_r_path_len = float(path_len(F_R))
    foot_r_displacement = float(displacement(F_R))
    foot_r_straightness = foot_r_displacement / (foot_r_path_len + EPS)

    # --- 10. Collect features in a dict ---
    feats = {
        "wrist_r_head_dist": wrist_r_head_dist,
        "wrist_r_midshoulder_dist": wrist_r_midshoulder_dist,
        "wrist_l_head_dist": wrist_l_head_dist,
        "guard_sym_ratio": guard_sym_ratio,
        "elbow_r_angle_center": elbow_r_angle_center,
        "shoulder_r_angle_center": shoulder_r_angle_center,
        "hip_r_angle_center": hip_r_angle_center,
        "knee_r_angle_center": knee_r_angle_center,
        "trunk_angle_center": trunk_angle_center,
        "wrist_r_speed_mean": wrist_r_speed_mean,
        "wrist_r_speed_max": wrist_r_speed_max,
        "wrist_r_range_x": wrist_r_range_x,
        "wrist_r_range_y": wrist_r_range_y,
        "elbow_r_angvel_mean": elbow_r_angvel_mean,
        "elbow_r_angvel_max": elbow_r_angvel_max,
        "elbow_r_angle_range": elbow_r_angle_range,
        "shoulder_r_angvel_mean": shoulder_r_angvel_mean,
        "shoulder_r_angvel_max": shoulder_r_angvel_max,
        "shoulder_r_angle_range": shoulder_r_angle_range,
        "hip_r_angvel_mean": hip_r_angvel_mean,
        "hip_r_angvel_max": hip_r_angvel_max,
        "hip_r_angle_range": hip_r_angle_range,
        "knee_r_angvel_mean": knee_r_angvel_mean,
        "knee_r_angvel_max": knee_r_angvel_max,
        "knee_r_angle_range": knee_r_angle_range,
        "foot_r_speed_mean": foot_r_speed_mean,
        "foot_r_speed_max": foot_r_speed_max,
        "foot_r_range_x": foot_r_range_x,
        "foot_r_range_y": foot_r_range_y,
        "knee_r_range_y": knee_r_range_y,
        "foot_r_path_len": foot_r_path_len,
        "foot_r_displacement": foot_r_displacement,
        "foot_r_straightness": foot_r_straightness,
        "wrist_r_path_len": wrist_r_path_len,
        "wrist_r_displacement": wrist_r_displacement,
        "wrist_r_straightness": wrist_r_straightness,
    }

    # Align with the feature_cols from training
    row = pd.DataFrame([feats]).reindex(columns=feature_cols, fill_value=0.0)
    return row


# =========================
# LOAD MODEL & MEDIAPIPE
# =========================
print(f"Loading RF model from {RF_MODEL_PATH}...")
bundle = joblib.load(RF_MODEL_PATH)
rf_model = bundle["model"]
feature_cols = bundle["feature_cols"]
print("✅ Model and feature_cols loaded.")

print(f"Loading Pose Landmarker from {POSE_TASK_PATH}...")
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_TASK_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
)
landmarker = vision.PoseLandmarker.create_from_options(options)
print("✅ Pose landmarker ready.")


# =========================
# LIVE WEBCAM LOOP
# =========================
cap = cv2.VideoCapture(CAMERA_INDEX)
window_lms = deque(maxlen=WINDOW_SIZE)

print("🎥 Starting live MMA action detection... (press 'q' to quit)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # MediaPipe VIDEO mode detection
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect_for_video(mp_image, timestamp_ms())

    if result.pose_landmarks:
        # Use first detected person
        window_lms.append(result.pose_landmarks[0])

        if len(window_lms) == WINDOW_SIZE:
            feats_df = build_features_from_window(list(window_lms), feature_cols)
            if feats_df is not None:
                pred = rf_model.predict(feats_df)[0]
                text = str(pred).upper()
                color = (0, 255, 0) if text != "NEUTRAL" else (255, 255, 0)
                cv2.putText(
                    frame,
                    text,
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.8,
                    color,
                    3,
                )
    else:
        cv2.putText(
            frame,
            "No pose detected",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )

    cv2.imshow("RF MMA Live", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Bye.")
