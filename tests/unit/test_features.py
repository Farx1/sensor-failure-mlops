import zipfile

from sensor_failure.features import CSV, ensure_data, to_frame


def test_ensure_data_downloads_once_then_reuses(tmp_path):
    src = tmp_path / "ds.zip"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr(CSV, "a,b\n1,2\n")
    data = tmp_path / "data"
    csv = ensure_data(data, src.as_uri())
    assert csv.read_text() == "a,b\n1,2\n"
    src.unlink()
    assert ensure_data(data, src.as_uri()) == csv  # no download: file already there


def test_to_frame_maps_field_names_to_dataset_columns():
    df = to_frame(type="L", air_temperature=1, process_temperature=2, rotational_speed=3,
                  torque=4, tool_wear=5)
    assert df.shape == (1, 6) and df["Torque [Nm]"][0] == 4 and df["Type"][0] == "L"
