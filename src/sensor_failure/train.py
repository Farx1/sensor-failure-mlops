import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sensor_failure.features import CATEGORICAL, TYPES, ensure_data, split

EXPERIMENT = "ai4i"
MODEL_NAME = "ai4i-failure"


class GateError(Exception):
    pass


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


def register(pipe, metrics, params):
    import mlflow.sklearn

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=Path("mlruns").resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        info = mlflow.sklearn.log_model(
            pipe, name="model", registered_model_name=MODEL_NAME, serialization_format="cloudpickle"
        )
    return info.registered_model_version


def finite(s):
    v = float(s)
    if not math.isfinite(v):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {s!r}")
    return v


def at_least_one(s):
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {s!r}")
    return v


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="models")
    p.add_argument("--n-estimators", type=at_least_one, default=100)
    p.add_argument("--register", action="store_true", help="log to MLflow, add a registry version")
    p.add_argument("--min-recall", type=finite, default=0.5)
    p.add_argument("--min-auc", type=finite, default=0.9)
    a = p.parse_args(argv)

    X_train, X_test, y_train, y_test = split(ensure_data(a.data_dir))
    pipe = build_pipeline(a.n_estimators).fit(X_train, y_train)
    pipe.set_params(rf__n_jobs=1)
    metrics = evaluate(pipe, X_test, y_test)
    try:
        check_gate(metrics, a.min_recall, a.min_auc)
    except GateError as e:
        raise SystemExit(str(e)) from e
    version = save(pipe, metrics, a.out_dir)
    out = {"model_version": version, **metrics}
    if a.register:
        out["registry_version"] = register(pipe, metrics, {"n_estimators": a.n_estimators})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
