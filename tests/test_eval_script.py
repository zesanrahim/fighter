import importlib.util
import json
from pathlib import Path


def _load_train_eval():
    spec = importlib.util.spec_from_file_location("train_eval", "scripts/train_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_cv_quick(tmp_path):
    train_eval = _load_train_eval()
    data = "csvs/final_training_6.csv"
    X, y = train_eval.ml_training.prepare_data(train_eval.ml_training.load_dataset(data))
    out = train_eval.run_cv(X, y, k=3, save_dir=str(tmp_path))

    metrics_file = Path(tmp_path) / "metrics" / "metrics.json"
    assert metrics_file.exists(), "metrics.json not created"

    cm_png = Path(tmp_path) / "confusion_matrices" / "confusion_total.png"
    assert cm_png.exists(), "confusion_total.png not created"

    with open(metrics_file, "r") as f:
        m = json.load(f)
    assert "aggregate" in m and isinstance(m["aggregate"], dict)

    report_file = Path(tmp_path) / "metrics" / "classification_report.txt"
    assert report_file.exists(), "classification_report.txt not created"
    
    f1 = m["aggregate"]["f1_weighted"]["mean"]
    print(f"Test F1 Score: {f1}")
    assert f1 > 0.0, "F1 score should be positive"
