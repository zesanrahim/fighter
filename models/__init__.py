import os

# Directory of this models folder
MODELS_DIR = os.path.dirname(os.path.abspath(__file__))

POSE_HEAVY_PATH = os.path.join(MODELS_DIR, "pose_landmarker_heavy.task")

RF_MODEL = os.path.join(MODELS_DIR, "rf_mma.pkl")

MODEL_IMAGE_DIR = os.path.dirname(os.path.abspath(__file__))

POSE_HEAVY_IMAGE_PATH = os.path.join(MODEL_IMAGE_DIR, "test_images", "img_00002.jpg")
