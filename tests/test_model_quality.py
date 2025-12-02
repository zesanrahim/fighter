import pytest
import pytest
import importlib.util
from pathlib import Path
import json
import sys

def _load_train_eval():
    spec = importlib.util.spec_from_file_location("train_eval", "scripts/train_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

train_eval = _load_train_eval()

def test_model_quality_thresholds(tmp_path):
    results = train_eval.main(data_path="csvs/final_training_6.csv", k=3)
    
    f1_mean = results["aggregate"]["f1_weighted"]["mean"]
    print(f"\nQuality Check - F1 Weighted Mean: {f1_mean:.4f}")
    
    assert f1_mean > 0.6, f"Model F1 score {f1_mean} is below acceptable threshold of 0.6"

    pass
