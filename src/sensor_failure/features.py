"""Dataset access and feature definitions.

Leakage: TWF, HDF, PWF, OSF, RNF are the causes that define `Machine failure`
(it is 1 when any of them is 1), so they are never used as features. UDI and
Product ID are identifiers.
"""

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
CSV = "ai4i2020.csv"
TARGET = "Machine failure"
TYPES = ["H", "L", "M"]

# API/CLI field name -> dataset column
FIELDS = {
    "type": "Type",
    "air_temperature": "Air temperature [K]",
    "process_temperature": "Process temperature [K]",
    "rotational_speed": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "tool_wear": "Tool wear [min]",
}
CATEGORICAL = ["Type"]
FEATURES = list(FIELDS.values())


def ensure_data(data_dir="data", url=URL):
    csv = Path(data_dir) / CSV
    if not csv.exists():
        csv.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url) as r:
            csv.write_bytes(zipfile.ZipFile(io.BytesIO(r.read())).read(CSV))
    return csv


def split(csv, test_size=0.2, seed=42):
    df = pd.read_csv(csv, encoding="utf-8-sig")
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=test_size, stratify=df[TARGET], random_state=seed
    )


def to_frame(**values):
    """One-row frame from API/CLI field names."""
    return pd.DataFrame([{col: values[key] for key, col in FIELDS.items()}])
