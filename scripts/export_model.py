"""Export registry version N to build/model-vN/ so an image can embed a frozen copy.

Usage: python scripts/export_model.py N
"""

import json
import os
import sys
from pathlib import Path

import mlflow

from sensor_failure.train import MODEL_NAME


def export(version, out_root="build"):
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    out = Path(out_root) / f"model-v{version}"
    out.mkdir(parents=True, exist_ok=True)
    uri = f"models:/{MODEL_NAME}/{version}"
    mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(out))
    (out / "metadata.json").write_text(json.dumps({"model_version": str(version)}))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2 or not (sys.argv[1].isascii() and sys.argv[1].isdigit()):
        sys.exit("usage: python scripts/export_model.py <version number>")
    print(export(sys.argv[1]))
