"""Constant-rate load generator (open loop: requests start on schedule, whatever the latency).

CLI: python scripts/loadgen.py --url http://localhost:30080 --rate 20 --duration 30 --out run.csv
Also imported by tests/e2e: LoadGen runs in a background thread and keeps every result in memory.
"""

import argparse
import csv
import http.client
import json
import math
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PAYLOAD = {"type": "L", "air_temperature": 298.1, "process_temperature": 308.6,
           "rotational_speed": 1551, "torque": 42.8, "tool_wear": 0}


def p95(values):
    """Nearest-rank 95th percentile; NaN if empty."""
    if not values:
        return math.nan
    s = sorted(values)
    return s[math.ceil(0.95 * len(s)) - 1]


class LoadGen:
    def __init__(self, url, rate=20, payload=PAYLOAD):
        self.url, self.rate, self.payload = url.rstrip("/") + "/predict", rate, payload
        self.rows = []  # (timestamp, latency_s, status, model_version)
        self._stop = threading.Event()
        self._thread = None

    def _one(self):
        req = urllib.request.Request(self.url, json.dumps(self.payload).encode(),
                                     {"content-type": "application/json"})
        start = time.time()
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                status, version = r.status, json.loads(r.read()).get("model_version", "")
        except urllib.error.HTTPError as e:
            status, version = e.code, ""
        except (OSError, ValueError, http.client.HTTPException):
            status, version = 0, ""
        self.rows.append((start, time.time() - start, status, version))  # list.append is atomic

    def _loop(self):
        interval, nxt = 1 / self.rate, time.monotonic()
        with ThreadPoolExecutor(max_workers=64) as pool:
            while not self._stop.is_set():
                pool.submit(self._one)
                nxt += interval
                time.sleep(max(0, nxt - time.monotonic()))

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()

    def p95_between(self, t0, t1):
        """p95 latency (s) of successful requests that started in [t0, t1)."""
        return p95([lat for ts, lat, st, _ in list(self.rows) if t0 <= ts < t1 and st == 200])

    def p95_last(self, seconds):
        now = time.time()
        return self.p95_between(now - seconds, now)

    def write_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "latency_s", "status", "model_version"])
            w.writerows(sorted(self.rows))


def p95_by_window(rows, window=5):
    """[(window start, n, p95)] over rows sorted by timestamp."""
    if not rows:
        return []
    out, t0 = [], rows[0][0]
    while t0 <= rows[-1][0]:
        lat = [r[1] for r in rows if t0 <= r[0] < t0 + window and r[2] == 200]
        out.append((t0, len(lat), p95(lat)))
        t0 += window
    return out


def positive(s):
    v = float(s)
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {s!r}")
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:30080")
    ap.add_argument("--rate", type=positive, default=20)
    ap.add_argument("--duration", type=positive, default=30)
    ap.add_argument("--window", type=positive, default=5)
    ap.add_argument("--out", default="loadgen.csv")
    a = ap.parse_args()
    g = LoadGen(a.url, a.rate).start()
    time.sleep(a.duration)
    g.stop()
    g.write_csv(a.out)
    for t, n, v in p95_by_window(sorted(g.rows), a.window):
        print(f"{time.strftime('%H:%M:%S', time.localtime(t))} n={n} p95={v * 1000:.1f}ms")
