import pandas as pd
import numpy as np
import os
from typing import Optional
from scipy.stats import skew  # <<<< NEW: Required for calculating motion snap

INPUT_CSV = "/Users/zesanrahim/dev/196/csvs/final_landmarks_4.csv"
OUTPUT_CSV = "final_training_5.csv"  # Renamed output file
WINDOW_SIZE = 15
EPS = 1e-8


def parse_action(action_str: str):
    if not isinstance(action_str, str):
        action_str = str(action_str)
    low = action_str.lower()
    if low.startswith("left_"):
        return "left", low.split("_", 1)[1]
    if low.startswith("right_"):
        return "right", low.split("_", 1)[1]
    return "none", low


def get_joint(window: pd.DataFrame, name: str) -> np.ndarray:
    return np.stack(
        [
            window[f"{name}_x"].to_numpy(dtype=float),
            window[f"{name}_y"].to_numpy(dtype=float),
            window[f"{name}_z"].to_numpy(dtype=float),
        ],
        axis=1,
    )


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    ba = a - b
    bc = c - b
    num = np.sum(ba * bc, axis=1)
    den = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    cos = np.clip(num / (den + EPS), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def speeds(arr: np.ndarray) -> np.ndarray:
    v = arr[1:] - arr[:-1]
    return np.linalg.norm(v, axis=1)


def path_len(arr: np.ndarray) -> float:
    return np.linalg.norm(arr[1:] - arr[:-1], axis=1).sum()


def displacement(arr: np.ndarray) -> float:
    return float(np.linalg.norm(arr[-1] - arr[0]))


def build_features_for_window(window: pd.DataFrame) -> Optional[dict]:
    T = len(window)
    if T != WINDOW_SIZE:
        return None

    center_idx = WINDOW_SIZE // 2
    side, base_action = window.iloc[center_idx][["side", "base_action"]]

    joint_names = [
        "nose",
        "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow",
        "left_wrist", "right_wrist",
        "left_hip", "right_hip",
        "left_knee", "right_knee",
        "left_ankle", "right_ankle",
        "left_foot_index", "right_foot_index",
    ]

    joints = {}
    for name in joint_names:
        arr = get_joint(window, name)
        if np.any(~np.isfinite(arr)):
            return None
        joints[name] = arr

    # --- 2. Center at mid-hip, scale by torso length, apply rotation ---
    
    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0

    for k in joints:
        joints[k] = joints[k] - mid_hip

    # Rotation Alignment (as before)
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
        joints[k] = joints[k] / torso_len

    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0
    nose = joints["nose"]

    # --- 3. Striker-Side Normalization (as before) ---
    if side == "left":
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

    # --- 4. Define Aliases (R=Striker, L=Rear/Lead) ---
    W_R = joints["right_wrist"]
    W_L = joints["left_wrist"]
    E_R = joints["right_elbow"]
    S_R = joints["right_shoulder"]
    H_R = joints["right_hip"]
    K_R = joints["right_knee"]
    A_R = joints["right_ankle"]
    F_R = joints["right_foot_index"]
    
    S_L = joints["left_shoulder"]  # Left Shoulder for Torso Twist
    H_L = joints["left_hip"]      # Left Hip for Torso Twist
    F_L = joints["left_foot_index"] # Left Foot for Cross Pivot (Rear Foot)
    
    mid_hip = (H_L + H_R) / 2.0
    mid_shoulder = (S_L + S_R) / 2.0
    nose = joints["nose"]

    c = center_idx
    
    # --- 5. Feature Calculations (Existing) ---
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

    wrist_speeds = speeds(W_R)
    wrist_r_speed_mean = float(wrist_speeds.mean())
    wrist_r_speed_max = float(wrist_speeds.max())
    wrist_r_range_x = float(W_R[:, 0].max() - W_R[:, 0].min())
    wrist_r_range_y = float(W_R[:, 1].max() - W_R[:, 1].min())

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

    knee_r_range_y = float(K_R[:, 1].max() - K_R[:, 1].min())
    foot_r_range_y = float(F_R[:, 1].max() - F_R[:, 1].min())
    foot_r_range_x = float(F_R[:, 0].max() - F_R[:, 0].min())

    foot_speeds = speeds(F_R)
    foot_r_speed_mean = float(foot_speeds.mean())
    foot_r_speed_max = float(foot_speeds.max())

    wrist_r_path_len = float(path_len(W_R))
    wrist_r_displacement = float(displacement(W_R))
    wrist_r_straightness = wrist_r_displacement / (wrist_r_path_len + EPS)

    foot_r_path_len = float(path_len(F_R))
    foot_r_displacement = float(displacement(F_R))
    foot_r_straightness = foot_r_displacement / (foot_r_path_len + EPS)
    
    # Directional features (already in your old live script, adding here for completeness)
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

    # --- 6. NEW JAB/CROSS DISTINCTION FEATURES ---

    # 1. Torso Twist Angle (Angle between Shoulder line and Hip line in X-Z plane)
    S_vec = S_R - S_L
    H_vec = H_R - H_L
    S_xz = S_vec[:, [0, 2]]
    H_xz = H_vec[:, [0, 2]]

    num_twist = np.sum(S_xz * H_xz, axis=1)
    den_twist = np.linalg.norm(S_xz, axis=1) * np.linalg.norm(H_xz, axis=1)
    cos_twist = np.clip(num_twist / (den_twist + EPS), -1.0, 1.0)
    torso_twist_angle = np.degrees(np.arccos(cos_twist))

    torso_twist_angle_center = float(torso_twist_angle[c])
    torso_twist_angle_range = float(torso_twist_angle.max() - torso_twist_angle.min()) # Cross uses more twist


    # 2. Rear Foot Motion (Left foot is the rear/pivot foot)
    foot_l_path_len = float(path_len(F_L))
    foot_l_displacement = float(displacement(F_L))
    foot_l_straightness = foot_l_displacement / (foot_l_path_len + EPS) # Low value suggests a pivot (Cross)
    foot_l_range_x = float(F_L[:, 0].max() - F_L[:, 0].min()) # Forward movement of rear foot (Cross)


    # 3. Wrist Velocity Skewness
    wrist_r_speed_skew = float(skew(wrist_speeds)) # Jab has higher skew (fast snap and stop)


    # 4. Wrist Maximum Forward Depth (Z is depth, relative to shoulder start)
    shoulder_start_z = S_R[0, 2]
    wrist_r_forward_depth = float(shoulder_start_z - W_R[:, 2].min()) # Cross should have larger depth extension


    # --- 7. Final Feature Dictionary (Including NEW features) ---
    row = {
        "video_id": window["video_id"].iloc[0],
        "start_frame": int(window["frame"].iloc[0]),
        "end_frame": int(window["frame"].iloc[-1]),
        "center_frame": int(window["frame"].iloc[c]),
        "label_action": base_action,
        "side": side,
        
        # Existing features (abbreviated list)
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

        # NEW JAB/CROSS FEATURES
        "torso_twist_angle_center": torso_twist_angle_center,
        "torso_twist_angle_range": torso_twist_angle_range,
        "foot_l_path_len": foot_l_path_len,
        "foot_l_straightness": foot_l_straightness,
        "foot_l_range_x": foot_l_range_x,
        "wrist_r_speed_skew": wrist_r_speed_skew,
        "wrist_r_forward_depth": wrist_r_forward_depth,
    }

    return row


print("Loading raw landmarks...")
df = pd.read_csv(INPUT_CSV)

side_base = df["action"].apply(lambda a: pd.Series(parse_action(a)))
side_base.columns = ["side", "base_action"]
df = pd.concat([df, side_base], axis=1)

df = df.sort_values(["video_id", "frame"]).reset_index(drop=True)

feature_rows = []
half = WINDOW_SIZE // 2

print("Building feature windows...")

for action_name, g in df.groupby("action"):
    g = g.sort_values("frame").reset_index(drop=True)
    n = len(g)
    print(f"action={action_name}, num_frames={n}")
    if n < WINDOW_SIZE:
        continue

    for start in range(0, n - WINDOW_SIZE + 1):
        window = g.iloc[start:start + WINDOW_SIZE]
        row = build_features_for_window(window)
        if row is not None:
            feature_rows.append(row)

print(f"Built {len(feature_rows)} windows, saving to {OUTPUT_CSV}...")
features_df = pd.DataFrame(feature_rows)
features_df.to_csv(OUTPUT_CSV, index=False)
print("Done.")