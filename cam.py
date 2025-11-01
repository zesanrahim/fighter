import os, time
import cv2
import mediapipe as mp
import numpy as np
import platform
from models import POSE_HEAVY_PATH # created in 196/models/__init__.py, a path to the pose landmarker model

# 1) Ensure the model file exists
model_path = POSE_HEAVY_PATH
if not os.path.isfile(model_path):
    raise FileNotFoundError(f"Model not found at: {model_path}")

# ---- MediaPipe tasks setup ----
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult



def print_result(result, output_image: mp.Image, timestamp_ms: int):
    
    if result.pose_landmarks:
        landmarks = result.pose_landmarks[0]
        positions = [(landmark.x, landmark.y, landmark.z) for landmark in landmarks]
        print(f"[{timestamp_ms} ms] landmarks: {len(landmarks)}, positions: {positions}")
    else:
        print(f"[{timestamp_ms} ms] landmarks: 0")


options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result
)

# ---- Use a Windows-friendly capture backend ----


def get_camera():
    if platform.system() == "Windows":
        # Try Windows-specific backends
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    else:
        # macOS and Linux
        cap = cv2.VideoCapture(0)
        
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Try a different index (1,2) or check privacy settings.")
    return cap

cap = get_camera()

# Try CAP_DSHOW; if it fails, try CAP_MSMF
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera. Try a different index (1,2) or check privacy settings.")

# Set a modest resolution to keep CPU predictable (optional)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Monotonic timestamp in milliseconds for LIVE_STREAM
def now_ms():
    return int(time.perf_counter() * 1000)

with PoseLandmarker.create_from_options(options) as landmarker:
    print("Press 'q' to exit.")
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            print("Failed to read frame.")
            break

        # (Optional) mirror for “selfie” view BEFORE processing
        frame_bgr = cv2.flip(frame_bgr, 1)

        # Convert BGR (OpenCV) -> RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Ensure uint8, contiguous
        if frame_rgb.dtype != np.uint8:
            frame_rgb = frame_rgb.astype(np.uint8, copy=False)
        if not frame_rgb.flags["C_CONTIGUOUS"]:
            frame_rgb = np.ascontiguousarray(frame_rgb)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,  # MediaPipe expects RGB/SRGB
            data=frame_rgb
        )

        landmarker.detect_async(mp_image, now_ms())

        # Show the original feed (BGR)
        cv2.imshow("Camera Feed", frame_bgr)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
