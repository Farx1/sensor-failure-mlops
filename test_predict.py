import json
import subprocess
import sys


def run(*args):
    return subprocess.run([sys.executable, "predict.py", *args], capture_output=True, text=True)


def test_normal():
    r = run("--torque", "40", "--rpm", "1500")
    assert r.returncode == 0
    assert json.loads(r.stdout) == {"prediction": 0, "model_version": "baseline"}


def test_low_power():
    assert json.loads(run("--torque", "10", "--rpm", "1500").stdout)["prediction"] == 1


def test_invalid():
    for bad in ("abc", "nan", "inf", "0", "-5"):
        r = run("--torque", bad, "--rpm", "1500")
        assert r.returncode != 0 and r.stdout == "" and "--torque" in r.stderr, bad


def test_missing():
    r = run("--torque", "40")
    assert r.returncode != 0 and r.stdout == "" and "--rpm" in r.stderr
