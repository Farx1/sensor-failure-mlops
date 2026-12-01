import argparse
import json
import math
import sys


def positive(name):
    def parse(s):
        v = float(s)
        if not math.isfinite(v) or v <= 0:
            raise argparse.ArgumentTypeError(f"{name} must be a finite number > 0, got {s!r}")
        return v
    return parse


def predict(torque, rpm):
    watts = torque * rpm * 2 * math.pi / 60
    return int(watts < 3500 or watts > 9000)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--torque", required=True, type=positive("--torque"))
    p.add_argument("--rpm", required=True, type=positive("--rpm"))
    a = p.parse_args()
    print(json.dumps({"prediction": predict(a.torque, a.rpm), "model_version": "baseline"}))
