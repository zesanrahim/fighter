import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles
POSE_CONN  = mp.solutions.pose.POSE_CONNECTIONS

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarkerOptions
import numpy as np
import pandas as pd
import time

_last_ms = None
def timestamp_ms():
    global _last_ms
    now = int(time.monotonic() * 1000)
    if _last_ms is None or now > _last_ms:
        _last_ms = now
    else:
        _last_ms += 1  # force monotonic
    return _last_ms


LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_WRIST, RIGHT_WRIST = 15, 16

def _col(prefix, i): return f"{prefix}_{i}"

def normalize_row(row):
    # 1) collect landmarks into arrays
    X = np.array([row[_col("x", i)] for i in range(33)], dtype=float)
    Y = np.array([row[_col("y", i)] for i in range(33)], dtype=float)
    Z = np.array([row[_col("z", i)] for i in range(33)], dtype=float)

    # guard against NaNs
    if np.isnan(X[[LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]]).any():
        return None

    # 2) translate to mid-hip
    hip_mid = np.array([(X[LEFT_HIP] + X[RIGHT_HIP]) / 2.0,
                        (Y[LEFT_HIP] + Y[RIGHT_HIP]) / 2.0])
    X -= hip_mid[0]; Y -= hip_mid[1]

    # 3) scale by shoulder width
    shoulder_vec = np.array([X[RIGHT_SHOULDER] - X[LEFT_SHOULDER],
                             Y[RIGHT_SHOULDER] - Y[LEFT_SHOULDER]])
    shoulder_dist = np.linalg.norm(shoulder_vec) + 1e-8
    X /= shoulder_dist; Y /= shoulder_dist; Z /= shoulder_dist

    # 4) rotate so shoulders are horizontal
    angle = np.arctan2(shoulder_vec[1], shoulder_vec[0])  # radians
    ca, sa = np.cos(-angle), np.sin(-angle)               # rotate by -angle
    X_rot = ca * X - sa * Y
    Y_rot = sa * X + ca * Y
    X, Y = X_rot, Y_rot

    # 5) mirror to canonical stance:
    # make sure "right shoulder" is to the right of "left shoulder" in the normalized frame
    if X[RIGHT_SHOULDER] < X[LEFT_SHOULDER]:
        X = -X  # horizontal flip
        # also swap left/right indices to keep semantic names aligned
        swap_pairs = [(11,12),(13,14),(15,16),(17,18),(19,20),(21,22),(23,24),
                      (25,26),(27,28),(29,30),(31,32)]
        for a,b in swap_pairs:
            X[a], X[b] = X[b], X[a]
            Y[a], Y[b] = Y[b], Y[a]
            Z[a], Z[b] = Z[b], Z[a]

    # rebuild a dict of normalized features with prefix n_
    out = {}
    for i in range(33):
        out[f"nx_{i}"] = X[i]
        out[f"ny_{i}"] = Y[i]
        out[f"nz_{i}"] = Z[i]
    # derived feature AFTER normalization (example)
    out["n_reach"] = out["nz_15"] - out["nz_11"]
    return out

def normalize_dataframe(df):
    rows = []
    keep = df.reset_index(drop=True)
    for idx, row in keep.iterrows():
        nor = normalize_row(row)
        if nor is None:
            continue
        rows.append({**row.to_dict(), **nor})
    return pd.DataFrame(rows)


# ----------------------------
# Temporal deltas and engineered features (from notebook)
# ----------------------------
def add_deltas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["folder", "frame"]).reset_index(drop=True)
    delta_df = df.copy()
    for axis in ["x", "y", "z"]:
        for i in range(33):
            col = f"{axis}_{i}"
            delta_df[f"d{axis}_{i}"] = df.groupby("folder")[col].diff().fillna(0.0)
    return delta_df

def distance(row, a, b):
    return np.sqrt(
        (row[f"x_{a}"] - row[f"x_{b}"])**2 +
        (row[f"y_{a}"] - row[f"y_{b}"])**2 +
        (row[f"z_{a}"] - row[f"z_{b}"])**2
    )

def angle_3d(a, b, c, row):
    """Angle at b formed by points a-b-c (in degrees) using raw x/y/z columns."""
    A = np.array([row[f"x_{a}"], row[f"y_{a}"], row[f"z_{a}"]])
    B = np.array([row[f"x_{b}"], row[f"y_{b}"], row[f"z_{b}"]])
    C = np.array([row[f"x_{c}"], row[f"y_{c}"], row[f"z_{c}"]])
    BA = A - B
    BC = C - B
    cosang = np.dot(BA, BC) / (np.linalg.norm(BA)*np.linalg.norm(BC) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))


df_strike = pd.read_csv(r"C:\Users\adamg\Desktop\COMP-3106\196\csvs\strike_frames_horizontal.csv")
df_neutral = pd.read_csv(r"C:\Users\adamg\Desktop\COMP-3106\196\csvs\neutral_frames_horizontal.csv")


df_strike_n  = normalize_dataframe(df_strike)
df_neutral_n = normalize_dataframe(df_neutral)
df_combined  = pd.concat([df_strike_n, df_neutral_n], ignore_index=True)

# Add temporal deltas on raw x/y/z and biomechanical features
df_combined = add_deltas(df_combined)
df_combined["right_reach_dist"] = df_combined.apply(lambda r: distance(r, 16, 12), axis=1)
df_combined["right_elbow_angle"] = df_combined.apply(lambda r: angle_3d(12, 14, 16, r), axis=1)

# Build feature set: normalized + deltas + engineered
feature_cols = [c for c in df_combined.columns if c.startswith(("nx_","ny_","nz_","n_reach","dx_","dy_","dz_"))]
feature_cols += ["right_reach_dist", "right_elbow_angle"]

X = df_combined[feature_cols]
y = df_combined["label"]

# Save training stats for inference-time scaling
norm_cols = list(X.columns)
feat_mean = X.mean()
feat_std  = X.std().replace(0, 1e-8)  # avoid divide-by-zero

# Standardize
X = (X - feat_mean) / feat_std

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
print(classification_report(y_test, pred))

# ----------------------------
# Load MediaPipe model (VIDEO MODE)
# ----------------------------
model_path = r"C:\Users\adamg\Desktop\COMP-3106\196\models\pose_landmarker_heavy.task"

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

landmarker = vision.PoseLandmarker.create_from_options(options)


# ----------------------------
# Convert a frame to model input features
# ----------------------------
prev_raw = None  # cache for computing deltas frame-to-frame

def frame_to_features(frame_rgb):
    # detect (VIDEO mode)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect_for_video(mp_image, timestamp_ms())
    return features_from_result(result, norm_cols, feat_mean, feat_std)

def features_from_result(result, norm_cols, feat_mean, feat_std):
    if not result.pose_landmarks:
        return None
    global prev_raw
    lm = result.pose_landmarks[0]

    # raw landmarks -> dict
    raw = {f"x_{i}": lm[i].x for i in range(33)}
    raw.update({f"y_{i}": lm[i].y for i in range(33)})
    raw.update({f"z_{i}": lm[i].z for i in range(33)})

    # normalize to canonical body frame
    nor = normalize_row(raw)
    if nor is None:
        return None

    # compute frame-to-frame deltas on raw coords
    deltas = {}
    if prev_raw is None:
        for i in range(33):
            deltas[f"dx_{i}"] = 0.0
            deltas[f"dy_{i}"] = 0.0
            deltas[f"dz_{i}"] = 0.0
    else:
        for i in range(33):
            deltas[f"dx_{i}"] = raw[f"x_{i}"] - prev_raw[f"x_{i}"]
            deltas[f"dy_{i}"] = raw[f"y_{i}"] - prev_raw[f"y_{i}"]
            deltas[f"dz_{i}"] = raw[f"z_{i}"] - prev_raw[f"z_{i}"]

    # engineered biomechanical features (from raw)
    rr = distance(raw, 16, 12)
    rea = angle_3d(12, 14, 16, raw)

    prev_raw = raw  # update cache

    # consolidate features
    feat_row = {
        **{k: v for k, v in nor.items() if k.startswith(("nx_","ny_","nz_","n_reach"))},
        **deltas,
        "right_reach_dist": rr,
        "right_elbow_angle": rea,
    }

    # align to training columns and standardize with training stats
    df_row = pd.DataFrame([feat_row]).reindex(columns=norm_cols, fill_value=0.0)
    df_row = (df_row - feat_mean) / feat_std
    return df_row



##Draw landmarks
def draw_pose_landmarks_bgr(frame_bgr, landmarks):
    """landmarks: sequence of 33 normalized landmarks (x,y in [0,1])."""
    landmark_list = landmark_pb2.NormalizedLandmarkList()
    landmark_list.landmark.extend([
        landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z,
                                        visibility=getattr(lm, "visibility", 0.0))
        for lm in landmarks
    ])
    mp_drawing.draw_landmarks(
        image=frame_bgr,
        landmark_list=landmark_list,
        connections=POSE_CONN,
        landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
    )

# ----------------------------
# Live Webcam Loop
# ----------------------------
cap = cv2.VideoCapture(0)

print("🎥 Starting live jab detection... (press Q to quit)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # One detection per frame, correct monotonic ms timestamps
    result = landmarker.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb),
        timestamp_ms()
    )

    # draw landmarks
    if result.pose_landmarks:
        for person_landmarks in result.pose_landmarks:
            draw_pose_landmarks_bgr(frame, person_landmarks)

    # build normalized features consistent with training
    features = features_from_result(result, norm_cols, feat_mean, feat_std)

    # classify + overlay
    if features is not None:
        pred = model.predict(features)[0]
        # Map label names to display text
        is_strike = (str(pred).lower() == "strike") or (str(pred).lower() == "jab")
        text, color = ("JAB", (0, 255, 0)) if is_strike else ("NEUTRAL", (255, 255, 0))
        cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 3)
    else:
        cv2.putText(frame, "No pose detected", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Live Jab Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
