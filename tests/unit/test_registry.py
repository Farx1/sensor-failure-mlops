import importlib.util
import runpy
from pathlib import Path

import mlflow
import pytest
from fastapi.testclient import TestClient

from sensor_failure import registry, train
from sensor_failure.api import app

ROOT = Path(__file__).resolve().parents[2]
BODY = {"type": "L", "air_temperature": 298.1, "process_temperature": 308.6,
        "rotational_speed": 1551, "torque": 42.8, "tool_wear": 0}


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def reg(data_dir, tmp_path_factory):
    """Fresh sqlite registry with v1 (10 trees) and v2 (20 trees)."""
    root = tmp_path_factory.mktemp("reg")
    mp = pytest.MonkeyPatch()
    mp.chdir(root)
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    for n in ("10", "20"):
        train.main(["--data-dir", str(data_dir), "--out-dir", str(root / "m"), "--register",
                    "--n-estimators", n, "--min-recall", "0.5", "--min-auc", "0.5"])
    yield root
    mp.undo()


def test_register_logs_params_and_metrics_per_version(reg):
    c = mlflow.MlflowClient()
    versions = sorted(int(v.version) for v in c.search_model_versions(f"name='{train.MODEL_NAME}'"))
    assert versions == [1, 2]
    run = c.get_run(c.get_model_version(train.MODEL_NAME, "2").run_id)
    assert run.data.params["n_estimators"] == "20" and run.data.metrics["roc_auc"] > 0.5


def test_alias_resolves_to_number_at_load_time(reg):
    c = mlflow.MlflowClient()
    uri = f"models:/{train.MODEL_NAME}@champion"
    c.set_registered_model_alias(train.MODEL_NAME, "champion", "1")
    assert registry.resolve(uri) == (train.MODEL_NAME, "1")
    c.set_registered_model_alias(train.MODEL_NAME, "champion", "2")
    assert registry.resolve(uri) == (train.MODEL_NAME, "2")


@pytest.mark.parametrize(
    "uri",
    [
        "models:/ai4i-failure/latest",
        "models:/ai4i-failure",
        "models:/ai4i-failure/²",
        "models:/ai4i-failure/٣",
    ],
)
def test_non_numeric_version_is_rejected(reg, uri):
    with pytest.raises(ValueError, match="expected models"):
        registry.resolve(uri)


def test_exported_model_serves_same_version_and_predictions(reg):
    exported = script("export_model").export("1", out_root=reg / "build")
    pipe_reg, v_reg = registry.load(f"models:/{train.MODEL_NAME}/1")
    pipe_dir, v_dir = registry.load(str(exported))
    assert v_reg == v_dir == "1"
    assert (pipe_reg.predict_proba(_row()) == pipe_dir.predict_proba(_row())).all()


@pytest.mark.parametrize("content", [None, "{", "{}"])
def test_local_load_rejects_missing_or_bad_metadata(tmp_path, content):
    if content is not None:
        (tmp_path / "metadata.json").write_text(content)
    with pytest.raises(ValueError, match="metadata.json"):
        registry.load(str(tmp_path))


def test_api_exposes_registry_version_number_not_alias(reg, monkeypatch):
    mlflow.MlflowClient().set_registered_model_alias(train.MODEL_NAME, "champion", "2")
    monkeypatch.setenv("MODEL_URI", f"models:/{train.MODEL_NAME}@champion")
    with TestClient(app) as c:
        assert c.get("/health").json()["model_version"] == "2"
        assert c.post("/predict", json=BODY).json()["model_version"] == "2"


def test_set_alias_script_moves_alias(reg, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["set_alias.py", "champion", "1"])
    runpy.run_path(str(ROOT / "scripts" / "set_alias.py"), run_name="__main__")
    assert "champion -> v1" in capsys.readouterr().out
    assert registry.resolve(f"models:/{train.MODEL_NAME}@champion")[1] == "1"


def test_resolve_accepts_multi_digit_ascii_version():
    assert registry.resolve("models:/ai4i-failure/12") == ("ai4i-failure", "12")


@pytest.mark.parametrize("version", ["latest", "²", "٣"])
def test_export_cli_rejects_non_number(monkeypatch, version):
    monkeypatch.setattr("sys.argv", ["export_model.py", version])
    with pytest.raises(SystemExit, match="usage"):
        runpy.run_path(str(ROOT / "scripts" / "export_model.py"), run_name="__main__")


@pytest.mark.parametrize(
    "argv",
    [
        ["set_alias.py"],
        ["set_alias.py", "champion", "latest"],
        ["set_alias.py", "champion", "²"],
        ["set_alias.py", "champion", "٣"],
    ],
)
def test_set_alias_cli_rejects_bad_args(argv, monkeypatch):
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="usage"):
        runpy.run_path(str(ROOT / "scripts" / "set_alias.py"), run_name="__main__")


def _row():
    from sensor_failure.features import to_frame

    return to_frame(**BODY)
