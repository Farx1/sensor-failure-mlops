import numpy as np
import pandas as pd
import pytest

from sensor_failure import train


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """Small synthetic stand-in for ai4i2020.csv (same columns, learnable target)."""
    rng = np.random.default_rng(0)
    n = 1500
    df = pd.DataFrame(
        {
            "UDI": range(1, n + 1),
            "Product ID": [f"P{i}" for i in range(n)],
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature [K]": rng.normal(300, 2, n),
            "Process temperature [K]": rng.normal(310, 1, n),
            "Rotational speed [rpm]": rng.normal(1500, 150, n),
            "Torque [Nm]": rng.normal(40, 10, n).clip(3),
            "Tool wear [min]": rng.integers(0, 250, n),
        }
    )
    power = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    df["Machine failure"] = ((power < 4500) | (power > 8500)).astype(int)
    d = tmp_path_factory.mktemp("data")
    df.to_csv(d / "ai4i2020.csv", index=False, encoding="utf-8-sig")
    return d


@pytest.fixture(scope="session")
def model_dir(data_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    train.main(["--data-dir", str(data_dir), "--out-dir", str(out), "--min-recall", "0.5",
                "--min-auc", "0.5"])
    return out
