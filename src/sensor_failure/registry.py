import json
from pathlib import Path

import mlflow.sklearn
from mlflow import MlflowClient


def resolve(uri):
    name, _, alias = uri.removeprefix("models:/").partition("@")
    if alias:
        return name, str(MlflowClient().get_model_version_by_alias(name, alias).version)
    name, _, version = name.partition("/")
    if not version.isdigit():
        raise ValueError(f"expected models:/<name>/<number> or models:/<name>@<alias>, got {uri!r}")
    return name, version


def load(uri):
    if uri.startswith("models:/"):
        name, version = resolve(uri)
        return mlflow.sklearn.load_model(f"models:/{name}/{version}"), version
    version = json.loads((Path(uri) / "metadata.json").read_text())["model_version"]
    return mlflow.sklearn.load_model(uri), version
