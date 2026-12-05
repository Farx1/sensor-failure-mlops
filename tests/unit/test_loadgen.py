import csv
import json
import runpy
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import loadgen
import pytest

ROOT = Path(__file__).resolve().parents[2]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        code = 500 if self.server.fail else 200
        body = json.dumps({"model_version": "7"}).encode()
        self.send_response(code)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


@pytest.fixture
def server():
    s = HTTPServer(("127.0.0.1", 0), Handler)
    s.fail = False
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()


def test_p95_nearest_rank():
    assert loadgen.p95(list(range(1, 101))) == 95
    assert loadgen.p95([3]) == 3
    assert loadgen.p95([]) != loadgen.p95([])  # NaN


def test_p95_by_window_splits_rows():
    rows = [(0.0, 0.1, 200, "1"), (1.0, 0.5, 200, "1"), (5.5, 0.2, 200, "1"), (6.0, 9, 500, "")]
    out = loadgen.p95_by_window(rows, window=5)
    assert [(n, p) for _, n, p in out] == [(2, 0.5), (1, 0.2)]


def test_p95_by_window_empty_rows():
    assert loadgen.p95_by_window([]) == []


def test_loadgen_holds_rate_and_records_versions(server, tmp_path):
    g = loadgen.LoadGen(f"http://127.0.0.1:{server.server_port}", rate=20).start()
    time.sleep(1.5)
    g.stop()
    assert 20 <= len(g.rows) <= 40
    assert {r[2] for r in g.rows} == {200} and {r[3] for r in g.rows} == {"7"}
    assert g.p95_last(5) < 1
    out = tmp_path / "run.csv"
    g.write_csv(out)
    rows = list(csv.reader(out.open()))
    assert rows[0] == ["timestamp", "latency_s", "status", "model_version"]
    assert len(rows) == len(g.rows) + 1


def test_loadgen_records_http_errors_and_connection_failures(server):
    server.fail = True
    g = loadgen.LoadGen(f"http://127.0.0.1:{server.server_port}", rate=20).start()
    time.sleep(0.5)
    g.stop()
    assert {r[2] for r in g.rows} == {500}
    dead = loadgen.LoadGen("http://127.0.0.1:1", rate=20).start()
    time.sleep(0.3)
    dead.stop()
    assert {r[2] for r in dead.rows} == {0}


def test_loadgen_stop_returns_promptly_at_low_rate(server):
    g = loadgen.LoadGen(f"http://127.0.0.1:{server.server_port}", rate=0.2).start()
    time.sleep(0.3)
    t0 = time.monotonic()
    g.stop()
    assert time.monotonic() - t0 < 1


class BodyHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.send_response(200)
        self.send_header("content-length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *_):
        pass


def test_loadgen_records_status_0_on_non_json_body():
    s = HTTPServer(("127.0.0.1", 0), BodyHandler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    g = loadgen.LoadGen(f"http://127.0.0.1:{s.server_port}", rate=10).start()
    time.sleep(1)
    g.stop()
    s.shutdown()
    assert len(g.rows) >= 1
    assert {r[2] for r in g.rows} == {0}


class JsonBodyHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.send_response(200)
        self.send_header("content-length", str(len(self.server.body)))
        self.end_headers()
        self.wfile.write(self.server.body)

    def log_message(self, *_):
        pass


@pytest.mark.parametrize("body,status,version", [(b"null", 0, ""), (b"[]", 0, ""),
                                                 (b'{"model_version":"1"}', 200, "1")])
def test_loadgen_handles_json_body_shape(body, status, version):
    s = HTTPServer(("127.0.0.1", 0), JsonBodyHandler)
    s.body = body
    threading.Thread(target=s.serve_forever, daemon=True).start()
    g = loadgen.LoadGen(f"http://127.0.0.1:{s.server_port}", rate=10).start()
    time.sleep(1)
    g.stop()
    s.shutdown()
    assert len(g.rows) >= 1
    assert {r[2] for r in g.rows} == {status} and {r[3] for r in g.rows} == {version}


@pytest.mark.parametrize("args", [["--window", "0"], ["--rate", "0"], ["--rate", "-1"],
                                  ["--duration", "-1"], ["--rate", "inf"]])
def test_loadgen_cli_rejects_invalid_number(args, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["loadgen.py", *args])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "scripts" / "loadgen.py"), run_name="__main__")
    assert e.value.code == 2
    assert args[0] in capsys.readouterr().err
