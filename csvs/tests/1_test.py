import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarkerOptions

df_strike = pd.read_csv("/Users/zesanrahim/dev/196/notebooks/strike_frames_horizontal.csv")
df_neutral = pd.read_csv("/Users/zesanrahim/dev/196/notebooks/neutral_frames_horizontal.csv")



df_combined = pd.concat([df_strike, df_neutral], ignore_index=True)

df_combined["reach"] = df_combined["z_15"] - df_combined["z_11"]  # right arm



X = df_combined.drop(columns=["folder", "frame", "label"])
y = df_combined["label"]

# Normalize
X = (X - X.mean()) / X.std()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
print(classification_report(y_test, pred))

# # ----------------------------
# # Load MediaPipe model (VIDEO MODE)
# # ----------------------------
# model_path = "/Users/zesanrahim/dev/196/models/pose_landmarker_heavy.task"

# options = PoseLandmarkerOptions(
#     base_options=BaseOptions(model_asset_path=model_path),
#     running_mode=vision.RunningMode.VIDEO,
#     num_poses=1
# )

# landmarker = vision.PoseLandmarker.create_from_options(options)


# # ----------------------------
# # Convert a frame to model input features
# # ----------------------------
# def frame_to_features(frame):
#     mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
#     timestamp = int(cv2.getTickCount() / cv2.getTickFrequency() * 1e9)
#     result = landmarker.detect_for_video(mp_image, timestamp)

#     if not result.pose_landmarks:
#         return None

#     lm_list = result.pose_landmarks[0]

#     # Build feature row
#     row = {}
#     for i in range(33):
#         row[f"x_{i}"] = lm_list[i].x
#         row[f"y_{i}"] = lm_list[i].y
#         row[f"z_{i}"] = lm_list[i].z

    
#     row["reach"] = row["z_15"] - row["z_11"]

#     df_row = pd.DataFrame([row])

#     df_row = (df_row - X.mean()) / X.std()

#     return df_row


# # ----------------------------
# # Live Webcam Loop
# # ----------------------------
# cap = cv2.VideoCapture(0)


# print("🎥 Starting live jab detection... (press Q to quit)")

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

#     features = frame_to_features(frame_rgb)

#     if features is not None:
#         pred = model.predict(features)[0]

#         # Draw label on frame
#         if pred == "jab":
#             color = (0, 255, 0)  # green
#             text = "🥊 JAB"
#         else:
#             color = (255, 255, 0)  # yellow
#             text = "🧍 NEUTRAL"

#         cv2.putText(frame, text, (30, 60),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 3)

#     else:
#         cv2.putText(frame, "No pose detected", (30, 60),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

#     cv2.imshow("Live Jab Detection", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()
