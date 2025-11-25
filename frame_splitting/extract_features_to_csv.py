import pandas as pd
import numpy as np
import os
from typing import Optional

INPUT_CSV = r"C:\Users\adamg\Desktop\COMP-3106\196\csvs\final_landmarks_4.csv"
OUTPUT_CSV = "final_training_6.csv"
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

    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0

    for k in joints:
        joints[k] = joints[k] - mid_hip

    # ALignment step
    # Rotate the pose so the line connecting the hips is parallel to the X-axis.
    # This makes the features invariant to the user's rotation relative to the camera.
    
    # Vector from left hip to right hip
    hip_diff = joints["right_hip"] - joints["left_hip"] # Shape: (T, 3)
    
    # Calculate angle in X-Z plane to rotate hip_diff to align with X-axis
    # We want to rotate by -theta, where theta is the angle of hip_diff
    theta = np.arctan2(hip_diff[:, 2], hip_diff[:, 0])
    c_rot = np.cos(-theta)
    s_rot = np.sin(-theta)
    
    # Apply rotation to all joints around Y-axis
    for k in joints:
        x = joints[k][:, 0].copy()
        z = joints[k][:, 2].copy()
        joints[k][:, 0] = x * c_rot - z * s_rot
        joints[k][:, 2] = x * s_rot + z * c_rot
    # -------------------------------

    torso_vec = mid_shoulder - mid_hip
    torso_len = np.linalg.norm(torso_vec, axis=1, keepdims=True)
    torso_len[torso_len < EPS] = 1.0
    for k in joints:
        joints[k] = joints[k] / torso_len

    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0
    nose = joints["nose"]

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

    c = center_idx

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

    # =================================================================
    # DIRECTIONAL FEATURES - CRUCIAL FOR PUNCH TYPE DISTINCTION
    # =================================================================
    
    # Wrist trajectory direction (start to end)
    wrist_r_delta = W_R[-1] - W_R[0]
    wrist_r_delta_x = float(wrist_r_delta[0])  # forward/back
    wrist_r_delta_y = float(wrist_r_delta[1])  # up/down (negative = up)
    wrist_r_delta_z = float(wrist_r_delta[2])  # depth
    
    # Wrist velocity components
    wrist_vel = W_R[1:] - W_R[:-1]
    wrist_r_vel_x_mean = float(wrist_vel[:, 0].mean())
    wrist_r_vel_y_mean = float(wrist_vel[:, 1].mean())
    wrist_r_vel_y_max = float(wrist_vel[:, 1].min())  # min is max upward
    wrist_r_vel_x_max = float(wrist_vel[:, 0].max())  # max forward
    
    # Height features at center frame
    wrist_r_y_center = float(W_R[c, 1])
    elbow_r_y_center = float(E_R[c, 1])
    shoulder_r_y_center = float(S_R[c, 1])
    
    # Wrist relative to body parts (key for uppercut detection)
    wrist_above_shoulder = float(wrist_r_y_center - shoulder_r_y_center)
    wrist_above_elbow = float(wrist_r_y_center - elbow_r_y_center)
    
    # Vertical vs horizontal motion ratio (uppercuts have high vertical bias)
    wrist_r_vertical_bias = abs(wrist_r_delta_y) / (abs(wrist_r_delta_x) + EPS)
    
    # Forward extension (jab/cross extend forward more than uppercut)
    wrist_r_x_center = float(W_R[c, 0])
    shoulder_r_x_center = float(S_R[c, 0])
    wrist_forward_extension = float(wrist_r_x_center - shoulder_r_x_center)
    
    # Elbow trajectory (uppercuts: elbow rises)
    elbow_r_delta_y = float(E_R[-1, 1] - E_R[0, 1])
    elbow_r_range_y = float(E_R[:, 1].max() - E_R[:, 1].min())
    
    # Wrist Z position (depth) - crosses have more depth change
    wrist_r_z_center = float(W_R[c, 2])
    wrist_r_range_z = float(W_R[:, 2].max() - W_R[:, 2].min())
    
    # Elbow angle at start vs end (uppercuts start more bent)
    elbow_r_angle_start = float(elbow_angles[0])
    elbow_r_angle_end = float(elbow_angles[-1])
    elbow_r_angle_change = float(elbow_r_angle_end - elbow_r_angle_start)
    
    # Shoulder rotation (crosses involve more shoulder rotation)
    shoulder_r_angle_start = float(shoulder_angles[0])
    shoulder_r_angle_end = float(shoulder_angles[-1])
    shoulder_r_angle_change = float(shoulder_r_angle_end - shoulder_r_angle_start)
    
    # =================================================================
    # UPPERCUT-SPECIFIC FEATURES
    # =================================================================
    
    # Wrist Y position at start vs end (uppercuts: wrist rises significantly)
    wrist_r_y_start = float(W_R[0, 1])
    wrist_r_y_end = float(W_R[-1, 1])
    wrist_r_y_rise = float(wrist_r_y_start - wrist_r_y_end)  # positive = upward motion
    
    # Elbow Y at start (uppercuts start with low elbow)
    elbow_r_y_start = float(E_R[0, 1])
    elbow_r_y_end = float(E_R[-1, 1])
    elbow_r_y_rise = float(elbow_r_y_start - elbow_r_y_end)  # positive = elbow rises
    
    # Wrist starts below elbow (key uppercut signature)
    wrist_below_elbow_start = float(W_R[0, 1] - E_R[0, 1])  # positive = wrist below elbow
    wrist_below_elbow_end = float(W_R[-1, 1] - E_R[-1, 1])
    
    # Elbow stays bent throughout (uppercut keeps ~90 degree bend)
    elbow_angle_min = float(elbow_angles.min())
    elbow_angle_max = float(elbow_angles.max())
    elbow_stays_bent = float(elbow_angle_max < 140)  # 1 if elbow never fully extends
    
    # Wrist-to-chin trajectory (uppercuts target chin area)
    # Chin approximated as nose position
    wrist_to_chin_start = float(np.linalg.norm(W_R[0] - nose[0]))
    wrist_to_chin_end = float(np.linalg.norm(W_R[-1] - nose[-1]))
    wrist_approaches_chin = float(wrist_to_chin_start - wrist_to_chin_end)  # positive = getting closer
    
    # Upward velocity in second half (uppercut accelerates upward)
    half_idx = WINDOW_SIZE // 2
    wrist_vel_y_first_half = float(wrist_vel[:half_idx, 1].mean()) if half_idx > 0 else 0.0
    wrist_vel_y_second_half = float(wrist_vel[half_idx:, 1].mean()) if half_idx < len(wrist_vel) else 0.0
    upward_acceleration = float(wrist_vel_y_first_half - wrist_vel_y_second_half)  # positive = accelerating up
    
    # Compact arm position (elbow close to body) - uppercuts keep elbow in
    elbow_to_hip_dist_start = float(np.linalg.norm(E_R[0] - H_R[0]))
    elbow_to_hip_dist_center = float(np.linalg.norm(E_R[c] - H_R[c]))
    elbow_stays_close = float(elbow_to_hip_dist_center < 1.0)  # normalized distance
    
    # Vertical dominance ratio (how much more vertical than horizontal)
    total_y_movement = float(np.abs(wrist_vel[:, 1]).sum())
    total_x_movement = float(np.abs(wrist_vel[:, 0]).sum())
    vertical_dominance = total_y_movement / (total_x_movement + EPS)

    row = {
        "video_id": window["video_id"].iloc[0],
        "start_frame": int(window["frame"].iloc[0]),
        "end_frame": int(window["frame"].iloc[-1]),
        "center_frame": int(window["frame"].iloc[c]),
        "label_action": base_action,
        "side": side,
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
        # NEW DIRECTIONAL FEATURES FOR PUNCH DISTINCTION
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
        "wrist_r_z_center": wrist_r_z_center,
        "wrist_r_range_z": wrist_r_range_z,
        "elbow_r_angle_start": elbow_r_angle_start,
        "elbow_r_angle_end": elbow_r_angle_end,
        "elbow_r_angle_change": elbow_r_angle_change,
        "shoulder_r_angle_start": shoulder_r_angle_start,
        "shoulder_r_angle_end": shoulder_r_angle_end,
        "shoulder_r_angle_change": shoulder_r_angle_change,
        # UPPERCUT-SPECIFIC FEATURES
        "wrist_r_y_start": wrist_r_y_start,
        "wrist_r_y_end": wrist_r_y_end,
        "wrist_r_y_rise": wrist_r_y_rise,
        "elbow_r_y_start": elbow_r_y_start,
        "elbow_r_y_end": elbow_r_y_end,
        "elbow_r_y_rise": elbow_r_y_rise,
        "wrist_below_elbow_start": wrist_below_elbow_start,
        "wrist_below_elbow_end": wrist_below_elbow_end,
        "elbow_angle_min": elbow_angle_min,
        "elbow_angle_max": elbow_angle_max,
        "elbow_stays_bent": elbow_stays_bent,
        "wrist_to_chin_start": wrist_to_chin_start,
        "wrist_to_chin_end": wrist_to_chin_end,
        "wrist_approaches_chin": wrist_approaches_chin,
        "wrist_vel_y_first_half": wrist_vel_y_first_half,
        "wrist_vel_y_second_half": wrist_vel_y_second_half,
        "upward_acceleration": upward_acceleration,
        "elbow_to_hip_dist_start": elbow_to_hip_dist_start,
        "elbow_to_hip_dist_center": elbow_to_hip_dist_center,
        "elbow_stays_close": elbow_stays_close,
        "vertical_dominance": vertical_dominance,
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
