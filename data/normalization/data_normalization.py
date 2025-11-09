import numpy as np

import numpy as np

def normalize_landmarks_3d(landmarks: dict) -> dict:
    """
    Normalize 3D landmarks (x, y, z) for translation, scale, and rotation.
    Keeps consistent orientation for all fighters regardless of camera distance.
    """

    # --- Convert to numpy arrays ---
    L = {name: np.array([lm["x"], lm["y"], lm["z"]]) for name, lm in landmarks.items()}

    # --- 1. Centering ---
    # Use mid-hip as the origin (body center)
    mid_hip = (L["left_hip"] + L["right_hip"]) / 2.0
    for k in L:
        L[k] -= mid_hip

    # --- 2. Scaling ---
    # Use shoulder width (distance between left/right shoulder) as body-scale reference
    shoulder_vec = L["right_shoulder"] - L["left_shoulder"]
    scale = np.linalg.norm(shoulder_vec)
    if scale < 1e-6:
        scale = 1.0
    for k in L:
        L[k] /= scale

    # --- 3. Rotation Alignment ---
    # Rotate so shoulders align with x-axis (remove yaw)
    # We rotate only in the x-y plane, z stays relative to body
    theta = np.arctan2(shoulder_vec[1], shoulder_vec[0])
    Rz = np.array([
        [ np.cos(-theta), -np.sin(-theta), 0 ],
        [ np.sin(-theta),  np.cos(-theta), 0 ],
        [ 0,               0,              1 ]
    ])
    for k in L:
        L[k] = Rz @ L[k]

    # --- 4. Optional Mirroring ---
    # (to unify stance)
    # if stance == "southpaw":
    #     for k in L: L[k][0] = -L[k][0]

    # --- 5. Output normalized landmarks ---
    normalized = {k: {"x": float(L[k][0]),
                      "y": float(L[k][1]),
                      "z": float(L[k][2])}
                  for k in L}

    return normalized
