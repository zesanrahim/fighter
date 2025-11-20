import os

# Directory of this models folder
MODELS_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root directory (parent of models/)
PROJECT_ROOT = os.path.dirname(MODELS_DIR)

CSVS_DIR = os.path.join(PROJECT_ROOT, "csvs")

POSE_HEAVY_PATH = os.path.join(MODELS_DIR, "pose_landmarker_heavy.task")

RF_MODEL = os.path.join(MODELS_DIR, "rf_mma.pkl")

MODEL_IMAGE_DIR = os.path.dirname(os.path.abspath(__file__))

POSE_HEAVY_IMAGE_PATH = os.path.join(MODEL_IMAGE_DIR, "test_images", "img_00002.jpg")

FINAL_LANDMARKS_CSV = os.path.join(CSVS_DIR, "final_landmarks.csv")
FINAL_LANDMARKS_CSV_2 = os.path.join(CSVS_DIR, "final_landmarks_2.csv")
FINAL_LANDMARKS_CSV_3 = os.path.join(CSVS_DIR, "final_landmarks_3.csv")
FINAL_LANDMARKS_CSV_4 = os.path.join(CSVS_DIR, "final_landmarks_4.csv")
FINAL_TRAINING_CSV = os.path.join(CSVS_DIR, "final_training.csv")
FINAL_TRAINING_CSV_2 = os.path.join(CSVS_DIR, "final_training_2.csv")
FINAL_TRAINING_CSV_3 = os.path.join(CSVS_DIR, "final_training_3.csv")
FINAL_TRAINING_CSV_4 = os.path.join(CSVS_DIR, "final_training_4.csv")

WINDOW_SZE = 15