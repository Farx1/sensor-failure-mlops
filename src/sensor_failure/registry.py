"""Load a model by MODEL_URI and report the registry version number actually loaded.

Aliases (`models:/name@alias`) are resolved to a number once, at load time: the
process keeps serving that version even if the alias moves later.
"""

import json
from pathlib import Path

import mlflow.sklearn
from mlflow import MlflowClient


def resolve(uri):
    """`models:/name@alias` or `models:/name/N` -> (name, N as str)."""
    name, _, alias = uri.removeprefix("models:/").partition("@")
    if alias:
        return name, str(MlflowClient().get_model_version_by_alias(name, alias).version)
    name, _, version = name.partition("/")
    if not version.isdigit():
        raise ValueError(f"expected models:/<name>/<number> or models:/<name>@<alias>, got {uri!r}")
    return name, version


def load(uri):
    """-> (sklearn pipeline, version string)."""
    if uri.startswith("models:/"):
        name, version = resolve(uri)
        return mlflow.sklearn.load_model(f"models:/{name}/{version}"), version
    # exported model dir (scripts/export_model.py): the version number lives in metadata.json
    version = json.loads((Path(uri) / "metadata.json").read_text())["model_version"]
    return mlflow.sklearn.load_model(uri), version
