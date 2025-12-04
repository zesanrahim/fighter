import os
import pickle
import pandas as pd
from ml_training import (
    load_dataset,
    prepare_data,
    split_data,
    train_model,
    evaluate_model,
    save_model
)

DATA_PATH = "/Users/zesanrahim/dev/196/csvs/final_training_6.csv"
MODEL_PATH = "/Users/zesanrahim/dev/196/models/rf_mma.pkl"

def test_load_dataset():
    df = load_dataset(DATA_PATH)
    assert not df.empty, "Dataset should not be empty"
    assert "action" in df.columns, "Dataset must contain an 'action' column"

def test_prepare_data():
    df = load_dataset(DATA_PATH)
    X, y = prepare_data(df)
    
    assert len(X) == len(y), "Features and labels must align"
    assert y.nunique() > 1, "There must be more than one class"
    assert X.isna().sum().sum() == 0, "Features contain NaN values"

def test_split_data():
    df = load_dataset(DATA_PATH)
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) > 0 and len(X_test) > 0
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
    assert y_train.nunique() == y.nunique(), "Stratification failed"

def test_train_model():
    df = load_dataset(DATA_PATH)
    X, y = prepare_data(df)
    X_train, _, y_train, _ = split_data(X, y)

    model = train_model(X_train, y_train)

    assert model is not None
    assert hasattr(model, "predict")

def test_model_performance():
    df = load_dataset(DATA_PATH)
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    model = train_model(X_train, y_train)
    score = evaluate_model(model, X_test, y_test)

    assert score > 0.5, f"F1-score too low: {score}"

def test_save_model():
    df = load_dataset(DATA_PATH)
    X, y = prepare_data(df)
    X_train, _, y_train, _ = split_data(X, y)
    model = train_model(X_train, y_train)

    save_model(model, MODEL_PATH)
    assert os.path.exists(MODEL_PATH), "Model file was not created"

    with open(MODEL_PATH, "rb") as f:
        loaded = pickle.load(f)

    assert loaded is not None
    os.remove(MODEL_PATH)
