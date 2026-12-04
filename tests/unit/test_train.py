import json

import pytest

from sensor_failure import train
from sensor_failure.features import FEATURES, split


def test_features_exclude_identifiers_and_leaking_targets():
    leaks = {"UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "Machine failure"}
    assert not leaks & set(FEATURES)


def test_split_is_stratified_80_20_and_reproducible(data_dir):
    X_tr, X_te, y_tr, y_te = split(data_dir / "ai4i2020.csv")
    assert len(X_te) == pytest.approx(0.2 * (len(X_tr) + len(X_te)), abs=1)
    assert y_tr.mean() == pytest.approx(y_te.mean(), abs=0.01)
    assert not set(X_tr.index) & set(X_te.index)
    assert split(data_dir / "ai4i2020.csv")[1].index.equals(X_te.index)


def test_train_writes_model_metadata_and_metrics(model_dir):
    assert (model_dir / "model.joblib").exists()
    version = json.loads((model_dir / "metadata.json").read_text())["model_version"]
    assert len(version) == len("local-") + 8
    m = json.loads((model_dir / "metrics.json").read_text())
    assert {"precision", "recall", "f1", "roc_auc", "test_size", "failure_rate"} <= m.keys()
    assert m["test_size"] == 300 and m["roc_auc"] > 0.9


def test_saved_model_predicts_single_threaded(model_dir):
    import joblib

    assert joblib.load(model_dir / "model.joblib").named_steps["rf"].n_jobs == 1


def test_gate_refuses_low_recall_and_does_not_save(data_dir, tmp_path):
    out = tmp_path / "m"
    with pytest.raises(SystemExit, match="gate failed"):
        train.main(["--data-dir", str(data_dir), "--out-dir", str(out), "--min-recall", "1.01"])
    assert not out.exists()


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--min-recall", "nan"),
        ("--min-auc", "nan"),
        ("--min-recall", "inf"),
        ("--n-estimators", "0"),
        ("--n-estimators", "-1"),
    ],
)
def test_invalid_arguments_are_rejected_before_training(data_dir, tmp_path, flag, value):
    out = tmp_path / "m"
    with pytest.raises(SystemExit) as e:
        train.main(["--data-dir", str(data_dir), "--out-dir", str(out), flag, value])
    assert e.value.code == 2
    assert not out.exists()


def test_gate_refuses_low_auc():
    with pytest.raises(train.GateError):
        train.check_gate({"recall": 1.0, "roc_auc": 0.5}, min_recall=0.5, min_auc=0.9)


def test_gate_accepts_good_model():
    train.check_gate({"recall": 0.9, "roc_auc": 0.95}, min_recall=0.5, min_auc=0.9)
