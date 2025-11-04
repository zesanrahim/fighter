import mediapipe as mp

from models import POSE_HEAVY_PATH, POSE_HEAVY_IMAGE_PATH

import cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

model_path = POSE_HEAVY_PATH
img_path = POSE_HEAVY_IMAGE_PATH

numpy_image = cv2.imread(img_path)
numpy_image = cv2.cvtColor(numpy_image, cv2.COLOR_BGR2RGB)

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_poses=2,
)

LANDMARK_NAMES = {
    0: "nose", 1: "left_eye_inner", 2: "left_eye", 3: "left_eye_outer",
    4: "right_eye_inner", 5: "right_eye", 6: "right_eye_outer",
    7: "left_ear", 8: "right_ear", 9: "mouth_left", 10: "mouth_right",
    11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow",
    14: "right_elbow", 15: "left_wrist", 16: "right_wrist",
    17: "left_pinky", 18: "right_pinky", 19: "left_index",
    20: "right_index", 21: "left_thumb", 22: "right_thumb",
    23: "left_hip", 24: "right_hip", 25: "left_knee",
    26: "right_knee", 27: "left_ankle", 28: "right_ankle",
    29: "left_heel", 30: "right_heel", 31: "left_foot_index",
    32: "right_foot_index"
}

with PoseLandmarker.create_from_options(options) as landmarker:
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=numpy_image)
    result = landmarker.detect(mp_image)

annotated_image = numpy_image.copy()
if result.pose_landmarks:
    for landmarks in result.pose_landmarks:
        landmark_list = landmark_pb2.NormalizedLandmarkList()
        landmark_list.landmark.extend([
            landmark_pb2.NormalizedLandmark(
                x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility
            ) for lm in landmarks
        ])

        mp_drawing.draw_landmarks(
            annotated_image,
            landmark_list,
            mp.solutions.pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
        )

    if len(result.pose_landmarks) == 2:
        landmarks1 = result.pose_landmarks[0]
        print("\nfirst fighter landmarks:") ## indicate right or left (Adam)
        for idx, landmark in enumerate(landmarks1):
            print(f"Landmark {idx} ({LANDMARK_NAMES.get(idx, 'unknown')}): x={landmark.x}, y={landmark.y}, z={landmark.z}")


        landmarks2 = result.pose_landmarks[1]
        print(" \nsecond fighter landmarks:") ## indicate right or left (Adam)
        for idx, landmark in enumerate(landmarks2):
            print(f"Landmark {idx} ({LANDMARK_NAMES.get(idx, 'unknown')}): x={landmark.x}, y={landmark.y}, z={landmark.z}")
    
    else:
        landmarks = result.pose_landmarks[0]
        for idx, landmarks in enumerate(landmarks):
            print(f"Landmark {idx} ({LANDMARK_NAMES.get(idx, 'unknown')}): x={landmarks.x}, y={landmarks.y}, z={landmarks.z}")

annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
cv2.imshow("Pose Landmarks", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
