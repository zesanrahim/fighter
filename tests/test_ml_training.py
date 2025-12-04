# ml_training.py
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

def load_dataset(path):
    df = pd.read_csv(path)
    # normalize label column name for downstream tests / code
    if "action" not in df.columns and "label_action" in df.columns:
        df["action"] = df["label_action"]
    return df

def prepare_data(df):
    # Accept either 'action' (tests expect) or 'label_action' (existing CSVs)
    if "action" in df.columns:
        label_col = "action"
    elif "label_action" in df.columns:
        label_col = "label_action"
    else:
        raise KeyError("Dataset missing required column 'action' or 'label_action'")

    # Labels
    y = df[label_col].astype(str)

    # Drop label and typical metadata columns that aren't features
    meta_cols = [label_col, "video_id", "start_frame", "end_frame", "center_frame", "side"]
    X = df.drop(columns=[c for c in meta_cols if c in df.columns])

    # Coerce all remaining columns to numeric (features). Non-convertible become NaN.
    X = X.apply(pd.to_numeric, errors="coerce")

    # Fill NaNs with column mean (if still NaN, fill with 0.0)
    X = X.fillna(X.mean()).fillna(0.0)

    return X, y

def split_data(X, y, test_size=0.2, seed=42):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)

def train_model(X_train, y_train, n_estimators=200):
    model = RandomForestClassifier(n_estimators=n_estimators)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    return f1_score(y_test, preds, average="weighted")

def save_model(model, path):
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return path
