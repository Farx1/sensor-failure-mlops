"""Point a registry alias at a version. Usage: python scripts/set_alias.py ALIAS VERSION"""

import os
import sys

import mlflow

from sensor_failure.train import MODEL_NAME

if __name__ == "__main__":
    if len(sys.argv) != 3 or not (sys.argv[2].isascii() and sys.argv[2].isdigit()):
        sys.exit("usage: python scripts/set_alias.py <alias> <version number>")
    alias, version = sys.argv[1:3]
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, alias, version)
    print(f"{MODEL_NAME}@{alias} -> v{version}")
