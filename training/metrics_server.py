#!/usr/bin/env python3
"""
Metrics server: shows the state of a training run as JSON.

    export TRAINING_METRICS_TOKEN=...      # choose a long random value
    python training/metrics_server.py

  GET /health                    "ok", no token needed
  GET /api/metrics               losses, GPU, disk, log, watchdog alerts
  GET /download/checkpoint.th    the model file (also history.json)

Everything except /health needs the header "Authorization: Bearer <token>", and
the server does not start without a token. It listens on 127.0.0.1:8080 only.
METRICS_HOST and METRICS_PORT change that, but this is plain HTTP: the token and
the model would cross the network unencrypted. From another machine, use an SSH
tunnel (ssh -L 8080:127.0.0.1:8080 <host>) or a proxy with TLS.

The dashboard of the web app at /dev reads this server.
"""

import hmac
import json
import math
import os
import re
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import run_config
import train_process
from watchdog_rules import best_valid, is_diverged

HOST = os.environ.get("METRICS_HOST", "127.0.0.1")
PORT = int(os.environ.get("METRICS_PORT", "8080"))
TOKEN = os.environ.get("TRAINING_METRICS_TOKEN", "")

# What svoice/solver.py writes. checkpoint.th also holds the best epoch.
DOWNLOADABLE_FILES = ["checkpoint.th", "history.json"]

# A tqdm line: "2%|▏  | 309/20000 [53:38<55:42:02, 10.18s/it]"
PROGRESS = re.compile(r"(\d+)%\|.*?\|\s*(\d+)/(\d+)\s*\[[^<]+<([^,]+),")


def human_size(size: float) -> str:
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def tail(path, count: int) -> list:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except FileNotFoundError:
        return []
    return [line.strip() for line in lines if line.strip()][-count:]


def parse_gpu(line: str) -> dict:
    """One CSV line from nvidia-smi. {} if it is something else, such as an error."""
    try:
        name, *numbers = line.strip().split(", ")
        temp, util, mem_used, mem_total = map(int, numbers)
    except ValueError:
        return {}
    return {"gpu_name": name, "gpu_temp": temp, "gpu_util": util,
            "gpu_mem_used": mem_used, "gpu_mem_total": mem_total}


def gpu_metrics() -> dict:
    """Name, temperature, load and memory of the first GPU. {} without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--id=0", "--format=csv,noheader,nounits",
             "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_gpu(out)


def disk_metrics() -> dict:
    usage = shutil.disk_usage(run_config.REPO_DIR)
    return {"disk_used": human_size(usage.used), "disk_total": human_size(usage.total),
            "disk_pct": round(100 * usage.used / usage.total)}


def dataset_progress(log_lines: list) -> str:
    """The newest tqdm progress in the dataset log, or ""."""
    for line in reversed(log_lines):
        found = PROGRESS.search(line)
        if found:
            percent, done, total, remaining = found.groups()
            return f"{percent}%, {done}/{total}, ETA {remaining}"
    return ""


def latest_number(history: list, key: str) -> float:
    """The newest usable value: a diverged epoch has NaN, which JSON cannot hold."""
    values = [h.get(key) for h in history]
    return next((v for v in reversed(values) if not is_diverged(v)), 0)


def json_safe(history: list) -> list:
    return [
        {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in h.items()}
        for h in history
    ]


def downloadable_files(run_dir) -> list:
    files = []
    for name in DOWNLOADABLE_FILES:
        path = run_dir / name
        if path.exists() and path.stat().st_size > 0:
            size = path.stat().st_size
            files.append({"name": name, "size_bytes": size, "size_human": human_size(size)})
    return files


def run_status(epochs: int, total: float, running: bool, trainer_log: list, progress: str) -> str:
    if epochs >= total:
        return "complete"
    if running:
        return "training" if epochs else "training (first epoch)"
    if epochs or trainer_log:
        return "stopped"
    return f"generating dataset ({progress})" if progress else "waiting"


def get_metrics() -> dict:
    params = run_config.load_params()
    history = run_config.load_history(params) or []
    trainer_log = tail(params.run_dir / "trainer.log", 20)
    dataset_log = tail(run_config.DATASET_LOG, 5)
    progress = dataset_progress(dataset_log)
    status = run_status(len(history), params.epochs, train_process.running_pid() is not None,
                        trainer_log, progress)
    try:
        watchdog = json.loads(run_config.ALERTS_FILE.read_text())
    except (FileNotFoundError, ValueError):
        watchdog = {"status": "off", "alerts": [], "auto_actions": [], "last_check": ""}

    return {
        "status": status,
        "gpu_name": "", "gpu_temp": 0, "gpu_util": 0, "gpu_mem_used": 0, "gpu_mem_total": 0,
        **gpu_metrics(),
        **disk_metrics(),
        "current_epoch": len(history),
        "total_epochs": params.epochs,
        "train_loss": latest_number(history, "train"),
        "valid_loss": latest_number(history, "valid"),
        "best_loss": best_valid(history) if best_valid(history) is not None else 999,
        "lr": params.lr,
        "history": json_safe(history),
        "log_tail": trainer_log or dataset_log,
        "dataset_progress": progress,
        "training_complete": status == "complete",
        "downloadable_files": downloadable_files(params.run_dir),
        "watchdog": watchdog,
    }


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_body(b"ok", "text/plain")
        elif not self.is_authorized():
            self.send_error(401, "Missing or wrong token")
        elif self.path == "/api/metrics":
            self.send_body(json.dumps(get_metrics(), allow_nan=False).encode(), "application/json")
        elif self.path.startswith("/download/"):
            self.send_download(self.path[len("/download/"):])
        else:
            self.send_error(404)

    def is_authorized(self) -> bool:
        given = self.headers.get("Authorization", "")
        return hmac.compare_digest(given.encode(), f"Bearer {TOKEN}".encode())

    def send_body(self, body: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_download(self, name: str):
        if name not in DOWNLOADABLE_FILES:
            self.send_error(400, "Invalid file")
            return
        try:
            file = open(run_config.load_params().run_dir / name, "rb")
        except FileNotFoundError:
            self.send_error(404, "File not found")
            return
        with file:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Content-Length", str(os.fstat(file.fileno()).st_size))
            self.end_headers()
            shutil.copyfileobj(file, self.wfile)

    def log_message(self, format, *args):
        pass


def main():
    if not TOKEN:
        sys.exit("Set TRAINING_METRICS_TOKEN: without a token, anyone who can reach this "
                 "port could download the model.")
    server = ThreadingHTTPServer((HOST, PORT), MetricsHandler)
    print(f"Metrics server on http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
