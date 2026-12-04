import argparse
import json
import math
from pathlib import Path

import joblib

from sensor_failure.features import FLOAT32_MAX, TYPES, to_frame


def load(model_dir="models"):
    d = Path(model_dir)
    version = json.loads((d / "metadata.json").read_text())["model_version"]
    return joblib.load(d / "model.joblib"), version


def predict_one(pipe, **features):
    proba = pipe.predict_proba(to_frame(**features))[0]
    return int(proba.argmax()), float(proba[1])


def number(name, allow_zero=False):
    def parse(s):
        v = float(s)
        if not math.isfinite(v) or v < 0 or v > FLOAT32_MAX or (v == 0 and not allow_zero):
            bound = ">= 0" if allow_zero else "> 0"
            raise argparse.ArgumentTypeError(
                f"{name} must be a finite number {bound} and <= {FLOAT32_MAX}, got {s!r}"
            )
        return v

    return parse


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--type", required=True, choices=TYPES)
    p.add_argument("--air-temperature", required=True, type=number("--air-temperature"))
    p.add_argument("--process-temperature", required=True, type=number("--process-temperature"))
    p.add_argument("--rpm", dest="rotational_speed", required=True, type=number("--rpm"))
    p.add_argument("--torque", required=True, type=number("--torque"))
    p.add_argument("--tool-wear", required=True, type=number("--tool-wear", allow_zero=True))
    p.add_argument("--model-dir", default="models")
    a = vars(p.parse_args(argv))
    try:
        pipe, version = load(a.pop("model_dir"))
    except FileNotFoundError as e:
        p.error(f"model not found ({e.filename}); run python -m sensor_failure.train")
    except (ValueError, KeyError, TypeError) as e:
        p.error(f"invalid model metadata ({e!r}); retrain with python -m sensor_failure.train")
    prediction, _ = predict_one(pipe, **a)
    print(json.dumps({"prediction": prediction, "model_version": version}))


if __name__ == "__main__":
    main()
