import argparse
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sensor_failure.features import CATEGORICAL, TYPES, ensure_data, split


class GateError(Exception):
    """Model is below the quality bar and must not be saved or registered."""


def build_pipeline(n_estimators=100):
    pre = ColumnTransformer(
        [("type", OneHotEncoder(categories=[TYPES]), CATEGORICAL)], remainder="passthrough"
    )
    rf = RandomForestClassifier(
        n_estimators=n_estimators, class_weight="balanced", random_state=42, n_jobs=-1
    )
    return Pipeline([("pre", pre), ("rf", rf)])


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]),
        "test_size": len(y_test),
        "failure_rate": float(y_test.mean()),
    }


def check_gate(metrics, min_recall, min_auc):
    if metrics["recall"] < min_recall or metrics["roc_auc"] < min_auc:
        raise GateError(
            f"gate failed: recall {metrics['recall']:.3f} (min {min_recall}), "
            f"roc_auc {metrics['roc_auc']:.3f} (min {min_auc})"
        )


def save(pipe, metrics, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = out / "model.joblib"
    joblib.dump(pipe, model)
    version = "local-" + hashlib.sha256(model.read_bytes()).hexdigest()[:8]
    (out / "metadata.json").write_text(json.dumps({"model_version": version}))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return version


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="models")
    p.add_argument("--n-estimators", type=int, default=100)
    p.add_argument("--min-recall", type=float, default=0.5)
    p.add_argument("--min-auc", type=float, default=0.9)
    a = p.parse_args(argv)

    X_train, X_test, y_train, y_test = split(ensure_data(a.data_dir))
    pipe = build_pipeline(a.n_estimators).fit(X_train, y_train)
    metrics = evaluate(pipe, X_test, y_test)
    try:
        check_gate(metrics, a.min_recall, a.min_auc)
    except GateError as e:
        raise SystemExit(str(e)) from e
    version = save(pipe, metrics, a.out_dir)
    print(json.dumps({"model_version": version, **metrics}))


if __name__ == "__main__":
    main()
