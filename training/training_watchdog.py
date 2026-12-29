#!/usr/bin/env python3
"""
Training watchdog: starts training, watches it and reacts.

    python training/training_watchdog.py

Every 10 minutes it looks at the loss history, the process and the disk:

  - training is not running      start it, or continue from the last checkpoint
  - it ends 4 times in a row
    without finishing an epoch   stop
  - the loss is NaN or huge      halve the learning rate, go back to the best epoch
  - no improvement in 30 epochs  the same
  - the disk is 85 % full        say so; with --clean-old-runs, delete the
                                 checkpoints and samples of other runs

The rules are in watchdog_rules.py and the training parameters in
run_config.py. Alerts go to watchdog_alerts.json, where metrics_server.py
reads them. Stopping the watchdog does not stop training.
"""

import argparse
import dataclasses
import json
import shutil
import sys
import time
from datetime import datetime

import run_config
import train_process
from watchdog_rules import CLEAN, CUT_RATE, START, STOP, Limits, Memory, Observation, decide

CHECK_INTERVAL = 600        # seconds
SETTLE_SECONDS = 60         # leave train.py this long to finish writing its files
LR_CUT_FACTOR = 0.5


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    run_config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(run_config.WATCHDOG_LOG, "a") as f:
        f.write(line + "\n")


# ── State on disk ────────────────────────────────────────────
def load_memory() -> Memory:
    try:
        return Memory(**json.loads(run_config.MEMORY_FILE.read_text()))
    except FileNotFoundError:
        return Memory()


def save_memory(memory: Memory) -> None:
    run_config.write_json(run_config.MEMORY_FILE, dataclasses.asdict(memory))


def load_alerts() -> dict:
    try:
        return json.loads(run_config.ALERTS_FILE.read_text())
    except (FileNotFoundError, ValueError):
        return {"alerts": [], "auto_actions": [], "status": "watching", "last_check": ""}


def report(level: str, message: str, action_taken: str = "") -> None:
    """Write to the log and to the alerts that the dashboards show."""
    entry = {"time": now(), "level": level, "message": message}
    alerts = load_alerts()
    if action_taken:
        entry["action_taken"] = action_taken
        alerts["auto_actions"] = (alerts["auto_actions"] + [entry])[-20:]
    alerts["alerts"] = (alerts["alerts"] + [entry])[-50:]
    run_config.write_json(run_config.ALERTS_FILE, alerts)
    log(f"[{level.upper()}] {message}" + (f": {action_taken}" if action_taken else ""))


def set_status(status: str) -> None:
    alerts = {**load_alerts(), "status": status, "last_check": now()}
    run_config.write_json(run_config.ALERTS_FILE, alerts)


# ── Looking ──────────────────────────────────────────────────
def is_settling(params) -> bool:
    """True just after an epoch: history.json is written before checkpoint.th."""
    try:
        age = time.time() - (params.run_dir / "history.json").stat().st_mtime
    except FileNotFoundError:
        return False
    return age < SETTLE_SECONDS


def disk_percent() -> int:
    usage = shutil.disk_usage(run_config.REPO_DIR)
    return round(100 * usage.used / usage.total)


# ── Acting ───────────────────────────────────────────────────
def old_run_files(params) -> list:
    """What svoice/solver.py leaves behind in the folders of runs other than this one."""
    outputs = params.run_dir.parent
    return sorted(
        path
        for pattern in ("exp_*/checkpoint.th", "exp_*/samples")
        for path in outputs.glob(pattern)
        if path.parent != params.run_dir
    )


def clean_disk(params, reason: str, allowed: bool) -> None:
    files = old_run_files(params)
    if not files:
        report("warning", f"{reason}. There are no older runs to delete")
    elif not allowed:
        report("warning", f"{reason}. Older runs take up space; start the watchdog with "
                          "--clean-old-runs to have it delete them")
    else:
        for path in files:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        report("info", reason, f"deleted the checkpoints and samples of older runs "
                               f"({len(files)} items)")


def cut_learning_rate(params):
    lower = dataclasses.replace(params, lr=params.lr * LR_CUT_FACTOR)
    run_config.save_params(lower)
    return lower


def carry_out(action, params, clean_old_runs: bool) -> None:
    if action.kind == START:
        pid = train_process.start(run_config.build_command(params, action.resume))
        report("action", action.reason,
               f"started training from the {action.resume} epoch (process {pid})")
    elif action.kind == CUT_RATE:
        train_process.stop()
        lower = cut_learning_rate(params)
        train_process.start(run_config.build_command(lower, action.resume))
        report("action", action.reason,
               f"learning rate {params.lr:g} to {lower.lr:g}, back to the best epoch")
    elif action.kind == STOP:
        train_process.stop()
        report("info", f"stopped: {action.reason}")
    elif action.kind == CLEAN:
        clean_disk(params, action.reason, clean_old_runs)
    else:
        report("warning", action.reason)


def check(clean_old_runs: bool = False) -> bool:
    """One look at the run. Returns False when the watchdog is done."""
    params = run_config.load_params()
    running = train_process.running_pid() is not None
    history = run_config.load_history(params)
    if history is None or (running and is_settling(params)):
        log("train.py is writing its files, looking again at the next check")
        return True

    memory = load_memory()
    if len(history) > memory.epochs_seen:
        latest = history[-1]
        log(f"Epoch {len(history)}: train={latest.get('train')} valid={latest.get('valid')}")

    seen = Observation(history=history, running=running, disk_pct=disk_percent())
    actions, memory = decide(seen, memory, Limits(total_epochs=params.epochs))
    # Saved first: a failure below must not make the next check cut the rate again.
    save_memory(memory)
    for action in actions:
        carry_out(action, params, clean_old_runs)
    set_status("stopped" if memory.stopped else "watching")
    return not memory.stopped


def main() -> None:
    parser = argparse.ArgumentParser(description="Start, watch and restart svoice training.")
    parser.add_argument("--interval", type=float, default=CHECK_INTERVAL,
                        help="seconds between checks (default: %(default)s)")
    parser.add_argument("--clean-old-runs", action="store_true",
                        help="when the disk fills up, delete checkpoints and samples of other runs")
    args = parser.parse_args()

    params = run_config.load_params()
    manifest = run_config.REPO_DIR / params.dataset / "tr" / "mix.json"
    if not manifest.exists():
        sys.exit(f"No dataset: {manifest} is missing. Run training/upgrade_training.sh first.")
    if load_memory().stopped:
        sys.exit(f"This run was stopped earlier: {load_memory().stopped}. To go on anyway, "
                 f"delete {run_config.MEMORY_FILE}")

    log(f"Watchdog started, checking every {args.interval:g} s")
    while True:
        try:
            if not check(args.clean_old_runs):
                return
        except Exception as e:  # one bad check must not leave the run unwatched
            log(f"Check failed: {type(e).__name__}: {e}")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
