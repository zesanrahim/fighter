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
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models import POSE_HEAVY_PATH, RF_MODEL

# CONFIG
RF_MODEL_PATH = RF_MODEL ## path to trained Random Forest model
POSE_TASK_PATH = POSE_HEAVY_PATH ## path to MediaPipe pose landmarker model
WINDOW_SIZE = 15 ## number of frames in sliding window          
CAMERA_INDEX = 0 ## default camera index               

EPS = 1e-8 ## small constant to avoid division by zero

# FEEDBACK SYSTEM
def generate_feedback(pred, feats_df):
    """
    params:
    pred: predicted class label (string)
    feats_df: DataFrame containing extracted features for the current window

    Analyze feature values to provide constructive real-time feedback.
    Returns list of feedback strings.
    """
    feedback = []
    pred = str(pred).upper()
    
    # Extract key features for analysis
    feats = feats_df.iloc[0]
    
    # Universal form checks
    elbow_angle = feats.get('elbow_r_angle_center', 180)
    shoulder_angle = feats.get('shoulder_r_angle_center', 180)
    hip_angle = feats.get('hip_r_angle_center', 180)
    knee_angle = feats.get('knee_r_angle_center', 180)
    trunk_angle = feats.get('trunk_angle_center', 180)
    
    wrist_speed = feats.get('wrist_r_speed_max', 0)
    wrist_straightness = feats.get('wrist_r_straightness', 0)
    guard_ratio = feats.get('guard_sym_ratio', 1.0)
    
    # Strike-specific feedback
    if pred == "NEUTRAL":
        feedback.append("NEUTRAL STANCE")
        if guard_ratio > 1.5 or guard_ratio < 0.7:
            feedback.append("! Balance your guard position")
        else:
            feedback.append("+ Good guard balance")
            
    elif "JAB" in pred or "CROSS" in pred:
        feedback.append(f"{pred}")
        
        # Check extension
        if elbow_angle > 160:
            feedback.append("+ Full arm extension")
        elif elbow_angle > 140:
            feedback.append("~ Extend more for power")
        else:
            feedback.append("! Straighten your arm")
        
        # Check trajectory
        if wrist_straightness > 0.85:
            feedback.append("+ Straight punch path")
        elif wrist_straightness > 0.7:
            feedback.append("~ Keep trajectory straighter")
        else:
            feedback.append("! Path too curved - drive forward")
        
        # Check shoulder rotation (especially for cross)
        shoulder_range = feats.get('shoulder_r_angle_range', 0)
        if "CROSS" in pred:
            if shoulder_range > 30:
                feedback.append("+ Good shoulder rotation")
            else:
                feedback.append("~ Rotate shoulders more")
        
        # Speed feedback
        if wrist_speed > 2.0:
            feedback.append("+ Explosive speed!")
        elif wrist_speed < 1.0:
            feedback.append("~ Snap it faster")
            
    elif "UPPERCUT" in pred:
        feedback.append(f"{pred}")
        
        # Check vertical rise
        wrist_rise = feats.get('wrist_r_y_rise', 0)
        if wrist_rise > 0.5:
            feedback.append("+ Strong upward drive")
        elif wrist_rise > 0.2:
            feedback.append("~ Rise more with your fist")
        else:
            feedback.append("! Drive upward to the chin")
        
        # Check elbow stays bent
        elbow_max = feats.get('elbow_angle_max', 180)
        if elbow_max < 140:
            feedback.append("+ Elbow stays compact")
        else:
            feedback.append("! Keep elbow bent throughout")
        
        # Check elbow close to body
        elbow_close = feats.get('elbow_stays_close', 0)
        if elbow_close > 0.5:
            feedback.append("+ Tight to the body")
        else:
            feedback.append("~ Keep elbow closer in")
            
    elif "KICK" in pred:
        feedback.append(f"{pred}")
        
        # Check leg extension
        if knee_angle > 160:
            feedback.append("+ Full leg extension")
        elif knee_angle > 140:
            feedback.append("~ Extend leg more")
        else:
            feedback.append("! Kick through the target")
        
        # Check hip rotation
        hip_range = feats.get('hip_r_angle_range', 0)
        if hip_range > 30:
            feedback.append("+ Good hip rotation")
        else:
            feedback.append("~ Rotate hips for power")
        
        # Check foot speed
        foot_speed = feats.get('foot_r_speed_max', 0)
        if foot_speed > 1.5:
            feedback.append("+ Explosive kick!")
        elif foot_speed < 0.8:
            feedback.append("~ Snap it faster")
            
    elif "KNEE" in pred:
        feedback.append(f"{pred}")
        
        # Check knee height
        knee_range_y = feats.get('knee_r_range_y', 0)
        if knee_range_y > 0.8:
            feedback.append("+ High knee drive")
        elif knee_range_y > 0.4:
            feedback.append("~ Drive knee higher")
        else:
            feedback.append("! Explode knee upward")
        
        # Check hip thrust
        hip_vel = feats.get('hip_r_angvel_max', 0)
        if hip_vel > 20:
            feedback.append("+ Strong hip thrust")
        else:
            feedback.append("~ Thrust hips forward")
    
    # Universal posture check
    if trunk_angle < 160 and pred != "NEUTRAL":
        feedback.append("! Keep torso upright")
    
    return feedback

# MediaPipe pose landmark indices (full body, 33 landmarks)
# This just maps mediapipe landmark names to their indices for easy access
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
# this function generates monotonic timestamps for MediaPipe VIDEO mode
def timestamp_ms():
    """Monotonic timestamp for MediaPipe VIDEO mode."""
    global _last_ts
    now = int(time.monotonic() * 1000)
    if _last_ts is None or now > _last_ts:
        _last_ts = now
    else:
        _last_ts += 1
    return _last_ts


# GEOMETRY HELPERS
def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """
    Angle at b formed by a-b-c for each frame.
    a, b, c: T*3 arrays.
    Returns T array of angles in degrees.
    """
    ba = a - b
    bc = c - b
    num = np.sum(ba * bc, axis=1)
    den = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    cos = np.clip(num / (den + EPS), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def speeds(arr: np.ndarray) -> np.ndarray:
    """Per-frame speed magnitudes for arr (T*3). Returns length T-1 array."""
    v = arr[1:] - arr[:-1]
    return np.linalg.norm(v, axis=1)


def path_len(arr: np.ndarray) -> float:
    """Sum of step lengths along a trajectory."""
    return float(np.linalg.norm(arr[1:] - arr[:-1], axis=1).sum())


def displacement(arr: np.ndarray) -> float:
    """Straight-line distance between first and last positions."""
    return float(np.linalg.norm(arr[-1] - arr[0]))



# FEATURE EXTRACTION (MATCHES TRAINING STYLE)
def build_features_from_window(window_lms, feature_cols):
    """
    window_lms: list of WINDOW_SIZE frames; each frame is a list of 33 mediapipe landmarks.
    Returns: pandas DataFrame with a single row containing features in feature_cols order.
    """
    T = len(window_lms)
    if T != WINDOW_SIZE:
        return None

    # 1. Build joint trajectories (T×3 arrays)
    # Convert raw landmarks into organized arrays - each joint gets 15 frames of (x,y,z) positions
    joints = {}
    for name, idx in JOINT_IDX.items():
        arr = np.array(
            [[lm[idx].x, lm[idx].y, lm[idx].z] for lm in window_lms],
            dtype=float
        )
        joints[name] = arr

    # 2. Center at mid-hip, scale by torso length (mid-shoulder to mid-hip)
    # Find the center point between both hips and both shoulders
    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0

    # Move everything so the hips are at (0,0,0) - makes position in frame not matter
    for k in joints:
        joints[k] = joints[k] - mid_hip

    # Alignment step - rotate person to always face forward
    # This way a jab looks the same whether you're standing at an angle or straight on
    
    # Get the line between the two hips
    hip_diff = joints["right_hip"] - joints["left_hip"]
    
    # Figure out how much we need to rotate to make the hips horizontal
    theta = np.arctan2(hip_diff[:, 2], hip_diff[:, 0])
    c_rot = np.cos(-theta)
    s_rot = np.sin(-theta)
    
    # Rotate all body parts by that amount (spinning around the vertical Y-axis)
    for k in joints:
        x = joints[k][:, 0].copy()
        z = joints[k][:, 2].copy()
        joints[k][:, 0] = x * c_rot - z * s_rot
        joints[k][:, 2] = x * s_rot + z * c_rot

    # Scale everything by torso length so tall/short people have same measurements
    torso_vec = mid_shoulder - mid_hip
    torso_len = np.linalg.norm(torso_vec, axis=1, keepdims=True)
    torso_len[torso_len < EPS] = 1.0  # avoid dividing by zero

    for k in joints:
        joints[k] = joints[k] / torso_len

    # Update the midpoints after all that rotation and scaling
    mid_hip = (joints["left_hip"] + joints["right_hip"]) / 2.0
    mid_shoulder = (joints["left_shoulder"] + joints["right_shoulder"]) / 2.0
    nose = joints["nose"]

    # Make right side always the striker side (handles lefties vs righties)
    # Look at the middle frame to decide
    c = WINDOW_SIZE // 2
    if joints["right_shoulder"][c, 0] < joints["left_shoulder"][c, 0]:
        # Mirror everything horizontally
        for k in joints:
            joints[k][:, 0] *= -1.0

        # Swap left and right body parts so right side is always the punching side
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

    # Shorthand variable names so we don't have to type joints["right_wrist"] a million times
    W_R = joints["right_wrist"]  # right wrist
    W_L = joints["left_wrist"]   # left wrist
    E_R = joints["right_elbow"]
    S_R = joints["right_shoulder"]
    H_R = joints["right_hip"]
    K_R = joints["right_knee"]
    A_R = joints["right_ankle"]
    F_R = joints["right_foot_index"]
    H_L = joints["left_hip"]
    S_L = joints["left_shoulder"]

    mid_hip = (H_L + H_R) / 2.0
    mid_shoulder = (S_L + S_R) / 2.0
    nose = joints["nose"]

    # 4. Static features at center frame
    # Check where wrists are relative to head/shoulders in the middle frame
    wrist_r_head_dist = float(np.linalg.norm(W_R[c] - nose[c]))
    wrist_r_midshoulder_dist = float(np.linalg.norm(W_R[c] - mid_shoulder[c]))
    wrist_l_head_dist = float(np.linalg.norm(W_L[c] - nose[c]))
    guard_sym_ratio = wrist_l_head_dist / (wrist_r_head_dist + EPS)  # are both hands equally guarding?

    # Calculate joint angles for all 15 frames (how bent is each joint?)
    elbow_angles = angle(S_R, E_R, W_R)       # shoulder-elbow-wrist angle
    shoulder_angles = angle(H_R, S_R, W_R)    # hip-shoulder-wrist angle
    hip_angles = angle(mid_shoulder, H_R, K_R)  # torso-hip-knee angle
    knee_angles = angle(H_R, K_R, A_R)        # hip-knee-ankle angle
    trunk_angles = angle(mid_hip, mid_shoulder, nose)  # how upright is torso?

    # Save just the middle frame's angles
    elbow_r_angle_center = float(elbow_angles[c])
    shoulder_r_angle_center = float(shoulder_angles[c])
    hip_r_angle_center = float(hip_angles[c])
    knee_r_angle_center = float(knee_angles[c])
    trunk_angle_center = float(trunk_angles[c])

    # 5. Wrist motion
    # How fast and how far does the wrist move?
    wrist_speeds = speeds(W_R)
    wrist_r_speed_mean = float(wrist_speeds.mean())
    wrist_r_speed_max = float(wrist_speeds.max())
    wrist_r_range_x = float(W_R[:, 0].max() - W_R[:, 0].min())  # forward/backward distance
    wrist_r_range_y = float(W_R[:, 1].max() - W_R[:, 1].min())  # up/down distance

    # 6. Elbow & shoulder angular motion
    # How fast are the joints rotating? (angular velocity)
    elbow_ang_vel = np.abs(np.diff(elbow_angles))
    shoulder_ang_vel = np.abs(np.diff(shoulder_angles))

    elbow_r_angvel_mean = float(elbow_ang_vel.mean())
    elbow_r_angvel_max = float(elbow_ang_vel.max())
    elbow_r_angle_range = float(elbow_angles.max() - elbow_angles.min())  # how much does it bend/straighten

    shoulder_r_angvel_mean = float(shoulder_ang_vel.mean())
    shoulder_r_angvel_max = float(shoulder_ang_vel.max())
    shoulder_r_angle_range = float(shoulder_angles.max() - shoulder_angles.min())

    # 7. Hip & knee angular motion
    # Same thing but for legs (important for kicks and knees)
    hip_ang_vel = np.abs(np.diff(hip_angles))
    knee_ang_vel = np.abs(np.diff(knee_angles))

    hip_r_angvel_mean = float(hip_ang_vel.mean())
    hip_r_angvel_max = float(hip_ang_vel.max())
    hip_r_angle_range = float(hip_angles.max() - hip_angles.min())

    knee_r_angvel_mean = float(knee_ang_vel.mean())
    knee_r_angvel_max = float(knee_ang_vel.max())
    knee_r_angle_range = float(knee_angles.max() - knee_angles.min())

    # 8. Leg position & motion
    # How high does the knee/foot go? How fast does the foot move?
    knee_r_range_y = float(K_R[:, 1].max() - K_R[:, 1].min())
    foot_r_range_y = float(F_R[:, 1].max() - F_R[:, 1].min())
    foot_r_range_x = float(F_R[:, 0].max() - F_R[:, 0].min())

    foot_speeds = speeds(F_R)
    foot_r_speed_mean = float(foot_speeds.mean())
    foot_r_speed_max = float(foot_speeds.max())

    # 9. Trajectory shape
    # Is the punch/kick path straight or curved?
    wrist_r_path_len = float(path_len(W_R))  # total distance traveled (curved path)
    wrist_r_displacement = float(displacement(W_R))  # straight line start to end
    wrist_r_straightness = wrist_r_displacement / (wrist_r_path_len + EPS)  # closer to 1.0 = straighter

    foot_r_path_len = float(path_len(F_R))
    foot_r_displacement = float(displacement(F_R))
    foot_r_straightness = foot_r_displacement / (foot_r_path_len + EPS)

    # 10. DIRECTIONAL FEATURES (crucial for punch type distinction)
    # Which direction did the wrist move? This helps tell jabs from uppercuts from hooks
    wrist_r_delta = W_R[-1] - W_R[0]  # change from first frame to last frame
    wrist_r_delta_x = float(wrist_r_delta[0])  # forward/back (positive = forward)
    wrist_r_delta_y = float(wrist_r_delta[1])  # up/down (negative = up in image coords)
    wrist_r_delta_z = float(wrist_r_delta[2])  # depth
    
    # How fast is it moving in each direction?
    wrist_vel = W_R[1:] - W_R[:-1]  # frame-to-frame velocity
    wrist_r_vel_x_mean = float(wrist_vel[:, 0].mean())  # average forward speed
    wrist_r_vel_y_mean = float(wrist_vel[:, 1].mean())  # average vertical speed
    wrist_r_vel_y_max = float(wrist_vel[:, 1].min())  # max upward speed (min because negative Y = up)
    wrist_r_vel_x_max = float(wrist_vel[:, 0].max())  # max forward speed
    
    # Where is the wrist relative to other body parts at the middle frame?
    wrist_r_y_center = float(W_R[c, 1])
    elbow_r_y_center = float(E_R[c, 1])
    shoulder_r_y_center = float(S_R[c, 1])
    
    # Is wrist above/below shoulder or elbow? (uppercuts have wrist near shoulder)
    wrist_above_shoulder = float(wrist_r_y_center - shoulder_r_y_center)  # negative = above
    wrist_above_elbow = float(wrist_r_y_center - elbow_r_y_center)
    
    # Did it move more vertically or horizontally? (uppercuts = more vertical, jabs = more horizontal)
    wrist_r_vertical_bias = abs(wrist_r_delta_y) / (abs(wrist_r_delta_x) + EPS)
    
    # How far forward is the wrist from the shoulder?
    wrist_r_x_center = float(W_R[c, 0])
    shoulder_r_x_center = float(S_R[c, 0])
    wrist_forward_extension = float(wrist_r_x_center - shoulder_r_x_center)  # jabs/crosses extend more
    
    # Does the elbow move up/down? (uppercuts: elbow rises, jabs: stays level)
    elbow_r_delta_y = float(E_R[-1, 1] - E_R[0, 1])
    elbow_r_range_y = float(E_R[:, 1].max() - E_R[:, 1].min())
    
    # Depth changes (crosses involve more body rotation so more depth movement)
    wrist_r_z_center = float(W_R[c, 2])
    wrist_r_range_z = float(W_R[:, 2].max() - W_R[:, 2].min())
    
    # Does the elbow bend or straighten during the motion?
    elbow_r_angle_start = float(elbow_angles[0])
    elbow_r_angle_end = float(elbow_angles[-1])
    elbow_r_angle_change = float(elbow_r_angle_end - elbow_r_angle_start)  # positive = straightening
    
    # How much does the shoulder rotate?
    shoulder_r_angle_start = float(shoulder_angles[0])
    shoulder_r_angle_end = float(shoulder_angles[-1])
    shoulder_r_angle_change = float(shoulder_r_angle_end - shoulder_r_angle_start)  # crosses rotate more
    
    # UPPERCUT-SPECIFIC FEATURES
    # These help distinguish uppercuts from other punches
    
    # Does the wrist rise upward significantly?
    wrist_r_y_start = float(W_R[0, 1])
    wrist_r_y_end = float(W_R[-1, 1])
    wrist_r_y_rise = float(wrist_r_y_start - wrist_r_y_end)  # positive = upward motion
    
    # Does the elbow also rise?
    elbow_r_y_start = float(E_R[0, 1])
    elbow_r_y_end = float(E_R[-1, 1])
    elbow_r_y_rise = float(elbow_r_y_start - elbow_r_y_end)  # positive = elbow rises
    
    # Is wrist below elbow at the start? (classic uppercut starting position)
    wrist_below_elbow_start = float(W_R[0, 1] - E_R[0, 1])  # positive = wrist below elbow
    wrist_below_elbow_end = float(W_R[-1, 1] - E_R[-1, 1])
    
    # Does the elbow stay bent the whole time? (uppercuts keep ~90 degree bend, jabs straighten)
    elbow_angle_min = float(elbow_angles.min())
    elbow_angle_max = float(elbow_angles.max())
    elbow_stays_bent = float(elbow_angle_max < 140)  # 1.0 if never straightens, 0.0 if it does
    
    # Is the wrist getting closer to the chin?
    wrist_to_chin_start = float(np.linalg.norm(W_R[0] - nose[0]))
    wrist_to_chin_end = float(np.linalg.norm(W_R[-1] - nose[-1]))
    wrist_approaches_chin = float(wrist_to_chin_start - wrist_to_chin_end)  # positive = getting closer
    
    # Does it speed up as it goes? (good uppercuts accelerate upward)
    half_idx = WINDOW_SIZE // 2
    wrist_vel_y_first_half = float(wrist_vel[:half_idx, 1].mean()) if half_idx > 0 else 0.0
    wrist_vel_y_second_half = float(wrist_vel[half_idx:, 1].mean()) if half_idx < len(wrist_vel) else 0.0
    upward_acceleration = float(wrist_vel_y_first_half - wrist_vel_y_second_half)  # positive = accelerating up
    
    # Is the elbow kept close to the body? (uppercuts are tight, hooks are wide)
    elbow_to_hip_dist_start = float(np.linalg.norm(E_R[0] - H_R[0]))
    elbow_to_hip_dist_center = float(np.linalg.norm(E_R[c] - H_R[c]))
    elbow_stays_close = float(elbow_to_hip_dist_center < 1.0)  # 1.0 = close, 0.0 = far
    
    # Overall, how much vertical vs horizontal motion?
    total_y_movement = float(np.abs(wrist_vel[:, 1]).sum())
    total_x_movement = float(np.abs(wrist_vel[:, 0]).sum())
    vertical_dominance = total_y_movement / (total_x_movement + EPS)  # higher = more vertical

    # --- 11. Collect all calculated features into a dictionary ---
    # This dict gets turned into a single row that the ML model can read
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
        # New directional features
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

    # Align with the feature_cols from training
    row = pd.DataFrame([feats]).reindex(columns=feature_cols, fill_value=0.0)
    return row


# LOAD MODEL & MEDIAPIPE
print(f"Loading RF model from {RF_MODEL_PATH}...")
bundle = joblib.load(RF_MODEL_PATH)
rf_model = bundle["model"]
feature_cols = bundle["feature_cols"]
print("Model and feature_cols loaded.")

print(f"Loading Pose Landmarker from {POSE_TASK_PATH}...")
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_TASK_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
)
landmarker = vision.PoseLandmarker.create_from_options(options)
print("✅ Pose landmarker ready.")


# LIVE WEBCAM LOOP
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    window_lms = deque(maxlen=WINDOW_SIZE)

    print("🎥 Starting live MMA action detection... (press 'q' to quit)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize frame for larger display (1.5x scale)
        frame = cv2.resize(frame, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)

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
                    
                    # Generate intelligent feedback
                    feedback_lines = generate_feedback(pred, feats_df)
                    
                    # Render feedback with color coding
                    y_offset = 50
                    for i, line in enumerate(feedback_lines):
                        # Color coding based on feedback type
                        if line.startswith("+"):
                            color = (0, 255, 0)  # Green for good
                            size = 0.7
                        elif line.startswith("~"):
                            color = (0, 200, 255)  # Orange for improvement
                            size = 0.7
                        elif line.startswith("!"):
                            color = (0, 100, 255)  # Red for correction
                            size = 0.7
                        else:
                            # Main action label
                            color = (0, 255, 0) if "NEUTRAL" not in line else (255, 255, 0)
                            size = 1.5
                        
                        cv2.putText(
                            frame,
                            line,
                            (30, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            size,
                            color,
                            2 if size > 1 else 1,
                        )
                        y_offset += 35 if size > 1 else 28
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

if __name__ == "__main__":
    main()
