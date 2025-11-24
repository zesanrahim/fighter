import cv2
import time
import joblib
import numpy as np
import pandas as pd
import mediapipe as mp
import sys
import os
from collections import deque
import pyttsx3  # <-- NEW (text-to-speech)

from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarkerOptions

# Add parent directory to path to import models
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models import POSE_HEAVY_PATH, RF_MODEL

# =========================
# CONFIG
# =========================
RF_MODEL_PATH = RF_MODEL  
POSE_TASK_PATH = POSE_HEAVY_PATH   
WINDOW_SIZE = 15      
CAMERA_INDEX = 0               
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
def angle(a, b, c):
    ba = a - b
    bc = c - b
    num = np.sum(ba * bc, axis=1)
    den = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    cos = np.clip(num / (den + EPS), -1.0, 1.0)
    return np.degrees(np.arccos(cos))

def speeds(arr):
    v = arr[1:] - arr[:-1]
    return np.linalg.norm(v, axis=1)

def path_len(arr):
    return float(np.linalg.norm(arr[1:] - arr[:-1], axis=1).sum())

def displacement(arr):
    return float(np.linalg.norm(arr[-1] - arr[0]))


# =========================
# FEATURE EXTRACTION
# =========================
def build_features_from_window(window_lms, feature_cols):
    T = len(window_lms)
    if T != WINDOW_SIZE:
        return None

    joints = {}
    for name, idx in JOINT_IDX.items():
        joints[name] = np.array(
            [[lm[idx].x, lm[idx].y, lm[idx].z] for lm in window_lms],
            dtype=float
        )

    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0

    for k in joints:
        joints[k] -= mid_hip

    hip_diff = joints["right_hip"] - joints["left_hip"]
    theta = np.arctan2(hip_diff[:, 2], hip_diff[:, 0])
    c_rot = np.cos(-theta)
    s_rot = np.sin(-theta)

    for k in joints:
        x = joints[k][:, 0].copy()
        z = joints[k][:, 2].copy()
        joints[k][:, 0] = x * c_rot - z * s_rot
        joints[k][:, 2] = x * s_rot + z * c_rot

    torso_vec = mid_shoulder - mid_hip
    torso_len = np.linalg.norm(torso_vec, axis=1, keepdims=True)
    torso_len[torso_len < EPS] = 1.0

    for k in joints:
        joints[k] /= torso_len

    c = WINDOW_SIZE // 2
    if joints["right_shoulder"][c, 0] < joints["left_shoulder"][c, 0]:
        for k in joints:
            joints[k][:, 0] *= -1.0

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

    # Aliases
    W_R = joints["right_wrist"]
    W_L = joints["left_wrist"]
    E_R = joints["right_elbow"]
    S_R = joints["right_shoulder"]
    H_R = joints["right_hip"]
    K_R = joints["right_knee"]
    A_R = joints["right_ankle"]
    F_R = joints["right_foot_index"]
    S_L = joints["left_shoulder"]
    H_L = joints["left_hip"]
    nose = joints["nose"]

    mid_hip = (H_L + H_R) / 2.0
    mid_shoulder = (S_L + S_R) / 2.0

    # ---- STATIC FEATURES ----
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

    # ---- WRIST MOTION ----
    wrist_speeds = speeds(W_R)
    wrist_r_speed_mean = float(wrist_speeds.mean())
    wrist_r_speed_max = float(wrist_speeds.max())
    wrist_r_range_x = float(W_R[:, 0].max() - W_R[:, 0].min())
    wrist_r_range_y = float(W_R[:, 1].max() - W_R[:, 1].min())

    # ---- ANGULAR MOTION ----
    elbow_ang_vel = np.abs(np.diff(elbow_angles))
    shoulder_ang_vel = np.abs(np.diff(shoulder_angles))

    elbow_r_angvel_mean = float(elbow_ang_vel.mean())
    elbow_r_angvel_max = float(elbow_ang_vel.max())
    elbow_r_angle_range = float(elbow_angles.max() - elbow_angles.min())

    shoulder_r_angvel_mean = float(shoulder_ang_vel.mean())
    shoulder_r_angvel_max = float(shoulder_ang_vel.max())
    shoulder_r_angle_range = float(shoulder_angles.max() - shoulder_angles.min())

    hip_ang_vel = np.abs(np.diff(hip_angles))
    knee_ang_vel = np.abs(np.diff(knee_angles))

    hip_r_angvel_mean = float(hip_ang_vel.mean())
    hip_r_angvel_max = float(hip_ang_vel.max())
    hip_r_angle_range = float(hip_angles.max() - hip_angles.min())

    knee_r_angvel_mean = float(knee_ang_vel.mean())
    knee_r_angvel_max = float(knee_ang_vel.max())
    knee_r_angle_range = float(knee_angles.max() - knee_angles.min())

    # ---- LEG MOTION ----
    knee_r_range_y = float(K_R[:, 1].max() - K_R[:, 1].min())
    foot_r_range_y = float(F_R[:, 1].max() - F_R[:, 1].min())
    foot_r_range_x = float(F_R[:, 0].max() - F_R[:, 0].min())

    foot_speeds = speeds(F_R)
    foot_r_speed_mean = float(foot_speeds.mean())
    foot_r_speed_max = float(foot_speeds.max())

    # ---- TRAJECTORY ----
    wrist_r_path_len = float(path_len(W_R))
    wrist_r_displacement = float(displacement(W_R))
    wrist_r_straightness = wrist_r_displacement / (wrist_r_path_len + EPS)

    foot_r_path_len = float(path_len(F_R))
    foot_r_displacement = float(displacement(F_R))
    foot_r_straightness = foot_r_displacement / (foot_r_path_len + EPS)

    # ---- DIRECTION ----
    wrist_r_delta = W_R[-1] - W_R[0]
    wrist_r_delta_x = float(wrist_r_delta[0])
    wrist_r_delta_y = float(wrist_r_delta[1])
    wrist_r_delta_z = float(wrist_r_delta[2])

    wrist_vel = W_R[1:] - W_R[:-1]
    wrist_r_vel_x_mean = float(wrist_vel[:, 0].mean())
    wrist_r_vel_y_mean = float(wrist_vel[:, 1].mean())
    wrist_r_vel_y_max = float(wrist_vel[:, 1].min())
    wrist_r_vel_x_max = float(wrist_vel[:, 0].max())

    wrist_r_y_center = float(W_R[c, 1])
    elbow_r_y_center = float(E_R[c, 1])
    shoulder_r_y_center = float(S_R[c, 1])

    wrist_above_shoulder = float(wrist_r_y_center - shoulder_r_y_center)
    wrist_above_elbow = float(wrist_r_y_center - elbow_r_y_center)

    wrist_r_vertical_bias = abs(wrist_r_delta_y) / (abs(wrist_r_delta_x) + EPS)

    wrist_r_x_center = float(W_R[c, 0])
    shoulder_r_x_center = float(S_R[c, 0])
    wrist_forward_extension = float(wrist_r_x_center - shoulder_r_x_center)

    elbow_r_delta_y = float(E_R[-1, 1] - E_R[0, 1])
    elbow_r_range_y = float(E_R[:, 1].max() - E_R[:, 1].min())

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
        "wrist_r_delta_x": wrist_r_delta_x,
        "wrist_r_delta_y": wrist_r_delta_y,
        "wrist_r_delta_z": wrist_r_delta_z,
        "wrist_r_vel_x_mean": wrist_r_vel_x_mean,
        "wrist_r_vel_y_mean": wrist_r_vel_y_mean,
        "wrist_r_vel_y_max": wrist_r_vel_y_max,
        "wrist_r_vel_x_max": wrist_r_vel_x_max,
        "wrist_r_y_center": wrist_r_y_center,
        "elbow_r_y_center": elbow_r_y_center,
        "shoulder_r_y_center": shoulder_r_y_center,
        "wrist_above_shoulder": wrist_above_shoulder,
        "wrist_above_elbow": wrist_above_elbow,
        "wrist_r_vertical_bias": wrist_r_vertical_bias,
        "wrist_r_x_center": wrist_r_x_center,
        "shoulder_r_x_center": shoulder_r_x_center,
        "wrist_forward_extension": wrist_forward_extension,
        "elbow_r_delta_y": elbow_r_delta_y,
        "elbow_r_range_y": elbow_r_range_y,
    }

    row = pd.DataFrame([feats]).reindex(columns=feature_cols, fill_value=0.0)
    return row


# =========================
# FEEDBACK ENGINE
# =========================
def generate_feedback(pred, f):
    fb = []

    # UNIVERSAL
    if f["guard_sym_ratio"] > 1.25:
        fb.append("Left hand dropping. Keep your guard up.")

    # ------------------ JAB ------------------
    if pred == "jab":
        if f["wrist_forward_extension"] < 0.15:
            fb.append("Extend your jab further.")
        if f["elbow_r_angle_center"] < 140:
            fb.append("Straighten your elbow on the jab.")
        if f["shoulder_r_angvel_max"] < 8:
            fb.append("Rotate your shoulder for more snap.")

    # ------------------ UPPERCUT ------------------
    if pred == "uppercut":
        if f["wrist_r_vertical_bias"] < 0.65:
            fb.append("Drive your uppercut upward.")
        if f["wrist_above_elbow"] > 0:
            fb.append("Keep your elbow under the uppercut.")
        if f["elbow_r_delta_y"] < 0.05:
            fb.append("Load the uppercut with more leg drive.")

    # ------------------ KICK ------------------
    if pred == "kick":
        if f["foot_r_range_y"] < 0.25:
            fb.append("Lift your knee higher before the kick.")
        if f["hip_r_angvel_max"] < 10:
            fb.append("Rotate your hip more for power.")

    # ------------------ KNEE ------------------
    if pred == "knee":
        if f["knee_r_range_y"] < 0.30:
            fb.append("Lift your knee higher.")
        if f["hip_r_angle_range"] < 8:
            fb.append("Drive your hips forward harder.")

    return fb


# =========================
# TEXT-TO-SPEECH
# =========================
tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", 175)
tts_engine.setProperty("volume", 1.0)

_last_feedback = ""
def speak_feedback(fb):
    global _last_feedback
    if not fb:
        return

    combined = ". ".join(fb)

    if combined != _last_feedback:
        tts_engine.say(combined)
        tts_engine.runAndWait()
        _last_feedback = combined


# =========================
# LOAD MODEL & MEDIAPIPE
# =========================
print(f"Loading RF model from {RF_MODEL_PATH}...")
bundle = joblib.load(RF_MODEL_PATH)
rf_model = bundle["model"]
feature_cols = bundle["feature_cols"]
print("Model ready.")

print(f"Loading Pose model {POSE_TASK_PATH}...")
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_TASK_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
)
landmarker = vision.PoseLandmarker.create_from_options(options)
print("Pose Landmarker ready.")


# =========================
# LIVE WEBCAM LOOP
# =========================
cap = cv2.VideoCapture(CAMERA_INDEX)
window_lms = deque(maxlen=WINDOW_SIZE)

print("🎥 Starting live MMA detection + coaching (press 'q' to quit)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect_for_video(mp_image, timestamp_ms())

    if result.pose_landmarks:
        window_lms.append(result.pose_landmarks[0])

        if len(window_lms) == WINDOW_SIZE:
            feats_df = build_features_from_window(list(window_lms), feature_cols)
            if feats_df is not None:

                pred = rf_model.predict(feats_df)[0]
                text = pred.upper()

                color = (0,255,0) if text != "neutral" else (255,255,0)
                cv2.putText(frame, text, (30,60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, color, 3)

                f = feats_df.iloc[0].to_dict()
                fb = generate_feedback(pred, f)

                y0 = 120
                for i, line in enumerate(fb[:2]):
                    cv2.putText(frame, line, (30, y0 + i*35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (255,255,255), 2)

                speak_feedback(fb)

    else:
        cv2.putText(frame, "No pose detected", (30,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0,0,255), 3)

    cv2.imshow("RF MMA Live", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Bye.")
