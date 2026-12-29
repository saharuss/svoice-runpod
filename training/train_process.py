"""Start, find and stop the one training process, by its process id."""

import os
import signal
import subprocess
import time

import run_config

STOP_TIMEOUT = 30  # seconds between asking the process to end and killing it

_child = None  # kept so that a process we started is reaped when it ends


def is_training(ps_line: str) -> bool:
    """Whether a line of `ps -o stat= -o command=` is train.py, and not one that has ended."""
    return "train.py" in ps_line and not ps_line.startswith("Z")


def running_pid():
    """
    The id of the training process, or None.

    The id comes from the file written at the start. The command line is checked
    as well, because the system can give an old id to another program.
    """
    if _child is not None:
        _child.poll()
    try:
        pid = int(run_config.PID_FILE.read_text())
    except (FileNotFoundError, ValueError):
        return None
    out = subprocess.run(
        ["ps", "-o", "stat=", "-o", "command=", "-p", str(pid)],
        capture_output=True, text=True, timeout=10,
    ).stdout.strip()
    return pid if is_training(out) else None


def start(command: list) -> int:
    """Start training in its own session, so it goes on when the watchdog ends."""
    global _child
    run_config.TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(run_config.TRAIN_LOG, "ab") as log:
        _child = subprocess.Popen(
            command, cwd=run_config.REPO_DIR, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    run_config.PID_FILE.write_text(str(_child.pid))
    return _child.pid


def stop() -> None:
    """End the training process and its data loader workers."""
    pid = running_pid()
    if pid is None:
        return
    # start() made the process the leader of its own group.
    os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + STOP_TIMEOUT
    while running_pid() is not None:
        if time.monotonic() > deadline:
            os.killpg(pid, signal.SIGKILL)
            deadline = float("inf")
        time.sleep(0.2)
