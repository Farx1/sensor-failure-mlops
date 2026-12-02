import zipfile

import pytest

from sensor_failure import features
from sensor_failure.features import CSV, TIMEOUT, ensure_data, to_frame


def test_ensure_data_downloads_once_then_reuses(tmp_path):
    src = tmp_path / "ds.zip"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr(CSV, "a,b\n1,2\n")
    data = tmp_path / "data"
    csv = ensure_data(data, src.as_uri())
    assert csv.read_text() == "a,b\n1,2\n"
    assert not list(data.glob("*.tmp"))
    src.unlink()
    assert ensure_data(data, src.as_uri()) == csv


def test_ensure_data_failure_leaves_no_csv(tmp_path, monkeypatch):
    def broken(url, timeout):
        raise OSError("network down")

    monkeypatch.setattr(features, "urlopen", broken)
    data = tmp_path / "data"
    with pytest.raises(OSError):
        ensure_data(data, "http://example.invalid/x.zip")
    assert not (data / CSV).exists()
    assert not list(data.glob("*.tmp"))


def test_ensure_data_passes_explicit_timeout(tmp_path, monkeypatch):
    seen = {}

    def spy(url, **kwargs):
        seen.update(kwargs)
        raise OSError("stop")

    monkeypatch.setattr(features, "urlopen", spy)
    with pytest.raises(OSError):
        ensure_data(tmp_path / "data", "http://example.invalid/x.zip")
    assert seen["timeout"] == TIMEOUT


def test_to_frame_maps_field_names_to_dataset_columns():
    df = to_frame(type="L", air_temperature=1, process_temperature=2, rotational_speed=3,
                  torque=4, tool_wear=5)
    assert df.shape == (1, 6) and df["Torque [Nm]"][0] == 4 and df["Type"][0] == "L"
