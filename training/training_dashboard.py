#!/usr/bin/env python3
"""
Local training dashboard: reads a training run on a Google Cloud machine over SSH.

    export GCP_PROJECT=... GCP_ZONE=... GCP_VM_NAME=...
    python training/training_dashboard.py
    open http://127.0.0.1:8787

Nothing has to run on the machine except training, started by training_watchdog.py:
the parameters and the process id come from the files it writes. This needs the gcloud
command, signed in, on this computer.

    GCP_PROJECT, GCP_ZONE, GCP_VM_NAME   the machine; required, no defaults
    GCLOUD_PATH           the gcloud command, if it is not on the PATH
    SVOICE_REMOTE_DIR     this repository on the machine (default: svoice-runpod
                          in the home folder)
    GPU_PRICE_PER_HOUR    shows a cost, counted from the start of this dashboard
    DASHBOARD_PORT        default 8787; it only listens on 127.0.0.1
"""

import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from metrics_server import dataset_progress, json_safe, latest_number, parse_gpu, run_status
from train_process import is_training
from watchdog_rules import best_valid

POLL_INTERVAL = 30  # seconds between looks at the machine
PORT = int(os.environ.get("DASHBOARD_PORT", "8787"))
PAGE = Path(__file__).with_name("training_dashboard.html")

# One SSH call per poll: every part of the output follows a line "@@<name>". The
# empty echo is there because history.json does not end with a line break.
REMOTE_SCRIPT = """
cd {folder} || exit 1
run=$(ls -td outputs/exp_*/ 2>/dev/null | head -1)
echo @@gpu; nvidia-smi --id=0 --format=csv,noheader,nounits \
  --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total
echo; echo @@params; cat outputs/watchdog/training_params.json
echo; echo @@process; ps -o stat= -o command= -p "$(cat outputs/watchdog/train.pid)"
echo; echo @@history; cat "$run/history.json"
echo; echo @@log; tail -n 20 "$run/trainer.log"
echo; echo @@dataset; tail -n 5 outputs/watchdog/upgrade.log
"""


class EpochClock:
    """Measures the time per epoch from the moments at which epochs were seen to finish."""

    def __init__(self):
        self.last_epoch = None
        self.first_change = self.last_change = None  # (epoch, time)

    def see(self, epoch: int, at: datetime) -> None:
        # The first look does not count: that epoch finished at an unknown time.
        if self.last_epoch is not None and epoch > self.last_epoch:
            self.last_change = (epoch, at)
            self.first_change = self.first_change or self.last_change
        self.last_epoch = epoch

    def finish_time(self, total_epochs: int):
        """When the run will end at the measured speed, or None if not known yet."""
        if not self.first_change or self.first_change == self.last_change:
            return None
        (epoch_0, time_0), (epoch_1, time_1) = self.first_change, self.last_change
        per_epoch = (time_1 - time_0) / (epoch_1 - epoch_0)
        return time_1 + per_epoch * max(0, total_epochs - epoch_1)


def split_sections(output: str) -> dict:
    sections, name = {}, None
    for line in output.splitlines():
        if line.startswith("@@"):
            name = line[2:]
            sections[name] = []
        elif name:
            sections[name].append(line)
    return {name: "\n".join(lines) for name, lines in sections.items()}


def parse_json(text: str, default):
    """The remote file may be missing, or half written at the moment it was read."""
    try:
        value = json.loads(text)
    except ValueError:
        return default
    return value if isinstance(value, type(default)) else default


def lines_of(sections: dict, name: str) -> list:
    return [line for line in sections.get(name, "").splitlines() if line.strip()]


def summarize(sections: dict) -> dict:
    """Turn the text from the machine into what the page shows."""
    params = parse_json(sections.get("params", ""), {})
    history = parse_json(sections.get("history", ""), [])
    trainer_log, dataset_log = lines_of(sections, "log"), lines_of(sections, "dataset")
    # Without a readable parameter file the total is unknown, so the run is not "complete".
    status = run_status(len(history), params.get("epochs") or math.inf,
                        is_training(sections.get("process", "").strip()),
                        trainer_log, dataset_progress(dataset_log))
    return {
        "status": status,
        "gpu_name": "", "gpu_temp": 0, "gpu_util": 0, "gpu_mem_used": 0, "gpu_mem_total": 0,
        **parse_gpu(sections.get("gpu", "")),
        "current_epoch": len(history),
        "total_epochs": params.get("epochs", 0),
        "train_loss": latest_number(history, "train"),
        "valid_loss": latest_number(history, "valid"),
        "best_loss": best_valid(history),
        "lr": params.get("lr", 0),
        "history": json_safe(history),
        "log_tail": trainer_log or dataset_log,
    }


class Machine:
    def __init__(self):
        try:
            self.name = os.environ["GCP_VM_NAME"]
            self.where = [f"--zone={os.environ['GCP_ZONE']}",
                          f"--project={os.environ['GCP_PROJECT']}"]
        except KeyError as missing:
            sys.exit(f"Set {missing.args[0]}. See the top of {Path(__file__).name}.")
        self.gcloud = os.environ.get("GCLOUD_PATH") or shutil.which("gcloud")
        if not self.gcloud:
            sys.exit("gcloud was not found. Install the Google Cloud CLI or set GCLOUD_PATH.")
        folder = os.environ.get("SVOICE_REMOTE_DIR", "svoice-runpod")
        self.script = REMOTE_SCRIPT.format(folder=shlex.quote(folder))

    def _run(self, *args, timeout) -> subprocess.CompletedProcess:
        return subprocess.run([self.gcloud, "compute", *args, *self.where, "--quiet"],
                              capture_output=True, text=True, timeout=timeout)

    def status(self) -> str:
        """The state Google reports, such as RUNNING or TERMINATED."""
        result = self._run("instances", "describe", self.name, "--format=value(status)",
                           timeout=30)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "gcloud failed")
        return result.stdout.strip()

    def read_run(self) -> dict:
        result = self._run("ssh", self.name, f"--command={self.script}", timeout=60)
        sections = split_sections(result.stdout)
        if not sections:
            raise RuntimeError(result.stderr.strip() or "no answer over SSH")
        return sections


state = {"vm_status": "unknown", "last_update": "", "error": "", "eta": "", "cost": None,
         **summarize({}), "status": "connecting"}
state_lock = threading.Lock()


def poll(machine: Machine, price_per_hour: float) -> None:
    """Background thread: look at the machine again and again."""
    clock, started = EpochClock(), datetime.now()
    while True:
        try:
            update = {"vm_status": machine.status(), "error": ""}
            if update["vm_status"] == "RUNNING":
                update |= summarize(machine.read_run())
                clock.see(update["current_epoch"], datetime.now())
                finish = clock.finish_time(update["total_epochs"])
                update["eta"] = finish.strftime("%b %d, %H:%M") if finish else ""
            else:
                update["status"] = "the machine is not running"
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            update = {"error": f"Cannot read the machine: {e}"}
        if price_per_hour:
            update["cost"] = (datetime.now() - started) / timedelta(hours=1) * price_per_hour
        update["last_update"] = datetime.now().strftime("%H:%M:%S")
        with state_lock:
            state.update(update)
        time.sleep(POLL_INTERVAL)


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body, content_type = PAGE.read_bytes(), "text/html; charset=utf-8"
        elif self.path == "/api/state":
            with state_lock:
                body, content_type = json.dumps(state).encode(), "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def main():
    machine = Machine()
    price = float(os.environ.get("GPU_PRICE_PER_HOUR", "0"))
    threading.Thread(target=poll, args=(machine, price), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), DashboardHandler)
    print(f"Watching {machine.name}. Dashboard: http://127.0.0.1:{PORT} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
