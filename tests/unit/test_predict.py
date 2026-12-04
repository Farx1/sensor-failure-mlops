import json
import subprocess
import sys

import pytest

from sensor_failure import predict

GOOD = ["--type", "L", "--air-temperature", "298", "--process-temperature", "308",
        "--rpm", "1500", "--torque", "40", "--tool-wear", "10"]


@pytest.fixture
def cli(model_dir, capsys):
    """In-process CLI call -> (exit code, stdout, stderr)."""
    def run(*args):
        try:
            predict.main(["--model-dir", str(model_dir), *args])
            code = 0
        except SystemExit as e:
            code = e.code
        out = capsys.readouterr()
        return code, out.out, out.err
    return run


def with_value(flag, value):
    args = list(GOOD)
    args[args.index(flag) + 1] = value
    return args


def test_valid_input_prints_one_json_line(cli):
    code, out, _ = cli(*GOOD)
    assert code == 0 and out.count("\n") == 1
    parsed = json.loads(out)
    assert parsed["prediction"] in (0, 1) and parsed["model_version"].startswith("local-")


def test_same_result_in_separate_processes(model_dir):
    cmd = [sys.executable, "-m", "sensor_failure.predict", "--model-dir", str(model_dir), *GOOD]
    first = subprocess.run(cmd, capture_output=True, text=True)
    second = subprocess.run(cmd, capture_output=True, text=True)
    assert first.returncode == 0 and first.stdout == second.stdout


def test_low_power_predicts_failure(cli):
    assert json.loads(cli(*with_value("--torque", "5"))[1])["prediction"] == 1


@pytest.mark.parametrize("flag", ["--air-temperature", "--process-temperature", "--rpm",
                                  "--torque", "--tool-wear"])
@pytest.mark.parametrize("bad", ["abc", "nan", "inf", "-5"])
def test_invalid_number_fails_naming_argument(cli, flag, bad):
    code, out, err = cli(*with_value(flag, bad))
    assert code != 0 and out == "" and flag in err


@pytest.mark.parametrize("flag", ["--air-temperature", "--process-temperature", "--rpm",
                                  "--torque", "--tool-wear"])
@pytest.mark.parametrize("too_big", ["1e308", "3.5e38"])
def test_above_float32_max_rejected_naming_argument(cli, flag, too_big):
    code, out, err = cli(*with_value(flag, too_big))
    assert code == 2 and out == "" and flag in err and "Traceback" not in err


def test_float32_max_torque_accepted(cli):
    assert cli(*with_value("--torque", "3.4e38"))[0] == 0


@pytest.mark.parametrize("flag", ["--air-temperature", "--rpm", "--torque"])
def test_zero_rejected_except_tool_wear(cli, flag):
    assert cli(*with_value(flag, "0"))[0] != 0


def test_zero_tool_wear_accepted(cli):
    assert cli(*with_value("--tool-wear", "0"))[0] == 0


def test_invalid_type_fails(cli):
    code, out, err = cli(*with_value("--type", "X"))
    assert code != 0 and out == "" and "--type" in err


def test_missing_argument_fails_naming_it(cli):
    code, out, err = cli(*GOOD[:-2])
    assert code != 0 and out == "" and "--tool-wear" in err


def test_missing_model_fails_cleanly(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        predict.main(["--model-dir", str(tmp_path), *GOOD])
    assert e.value.code != 0
    out = capsys.readouterr()
    assert out.out == "" and "model not found" in out.err


@pytest.mark.parametrize("content", ["{not json", "{}"])
def test_invalid_metadata_fails_cleanly(tmp_path, capsys, content):
    (tmp_path / "metadata.json").write_text(content)
    with pytest.raises(SystemExit) as e:
        predict.main(["--model-dir", str(tmp_path), *GOOD])
    assert e.value.code == 2
    out = capsys.readouterr()
    assert out.out == "" and "invalid model metadata" in out.err


def test_predict_one_returns_label_and_probability(model_dir):
    pipe, _ = predict.load(model_dir)
    label, proba = predict.predict_one(
        pipe, type="L", air_temperature=298, process_temperature=308,
        rotational_speed=1500, torque=5, tool_wear=0,
    )
    assert label == 1 and 0.5 < proba <= 1
