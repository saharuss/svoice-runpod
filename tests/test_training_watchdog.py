"""The watchdog against a small stand-in for train.py, with real processes and files."""

import json
import os
import sys
import time

import pytest

import run_config
import train_process
import training_watchdog as watchdog
from run_config import TrainingParams

# Writes its arguments down and then waits, like a run in the middle of an epoch.
FAKE_TRAIN = """
import json, sys, time
with open("commands.jsonl", "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
time.sleep(60)
"""


@pytest.fixture
def training(run, monkeypatch):
    (run / "train.py").write_text(FAKE_TRAIN)
    monkeypatch.setattr(watchdog, "disk_percent", lambda: 10)
    monkeypatch.setattr(watchdog, "SETTLE_SECONDS", 0)
    yield run
    train_process.stop()


def wait_for_commands(folder, count):
    """The arguments of every start so far, once there are `count` of them."""
    path = folder / "commands.jsonl"
    for _ in range(200):
        lines = path.read_text().splitlines() if path.exists() else []
        if len(lines) >= count:
            return [json.loads(line) for line in lines]
        time.sleep(0.05)
    raise AssertionError(f"train.py was started {len(lines)} times, not {count}")


def write_history(folder, valid_losses):
    run_dir = folder / "outputs" / TrainingParams().run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    history = [{"train": loss, "valid": loss} for loss in valid_losses]
    (run_dir / "history.json").write_text(json.dumps(history))


def kill_training():
    os.kill(train_process.running_pid(), 9)
    while train_process.running_pid() is not None:
        time.sleep(0.05)


def test_start_then_restart_after_a_crash(training):
    assert watchdog.check()
    first = wait_for_commands(training, 1)[0]
    pid = train_process.running_pid()
    assert pid is not None

    assert watchdog.check()
    assert train_process.running_pid() == pid  # a healthy run is left alone

    write_history(training, [3.0, 2.0])
    assert watchdog.check()
    kill_training()  # in the middle of epoch 3: the history does not change
    assert watchdog.check()
    assert wait_for_commands(training, 2)[1] == first
    assert train_process.running_pid() not in (None, pid)


def test_a_plateau_restarts_training_once_with_half_the_rate(training):
    watchdog.check()
    wait_for_commands(training, 1)
    old_pid = train_process.running_pid()
    write_history(training, [1.0] * 40)
    for _ in range(3):
        assert watchdog.check()

    commands = wait_for_commands(training, 2)
    assert len(commands) == 2
    assert "lr=0.0003" in commands[0]
    assert "lr=0.00015" in commands[1]
    assert "continue_best=True" in commands[1]
    assert train_process.running_pid() != old_pid
    assert run_config.load_params().lr == 1.5e-4

    actions = json.loads(run_config.ALERTS_FILE.read_text())["auto_actions"]
    assert actions[-1]["message"] == "no improvement in 30 epochs"
    assert "0.0003 to 0.00015" in actions[-1]["action_taken"]


def test_a_finished_run_ends_the_watchdog(training):
    write_history(training, [5.0 - 0.01 * i for i in range(TrainingParams().epochs)])
    assert watchdog.check() is False
    assert json.loads(run_config.ALERTS_FILE.read_text())["status"] == "stopped"
    assert not (training / "commands.jsonl").exists()


def test_files_that_are_still_being_written_are_left_for_the_next_check(training, monkeypatch):
    watchdog.check()
    monkeypatch.setattr(watchdog, "SETTLE_SECONDS", 60)
    write_history(training, [1.0] * 40)
    assert watchdog.check()
    assert run_config.load_params().lr == TrainingParams().lr


def test_a_reused_process_id_is_not_taken_for_training(training):
    run_config.STATE_DIR.mkdir(parents=True)
    run_config.PID_FILE.write_text(str(os.getpid()))
    assert "train.py" not in " ".join(sys.argv)
    assert train_process.running_pid() is None


def test_clean_up_deletes_only_older_runs_and_only_when_allowed(training):
    outputs = training / "outputs"
    current = outputs / TrainingParams().run_name
    for folder in (current, outputs / "exp_old"):
        (folder / "samples").mkdir(parents=True)
        (folder / "checkpoint.th").write_text("weights")
        (folder / "history.json").write_text("[]")

    watchdog.clean_disk(TrainingParams(), "the disk is 90% full", allowed=False)
    assert (outputs / "exp_old" / "checkpoint.th").exists()

    watchdog.clean_disk(TrainingParams(), "the disk is 90% full", allowed=True)
    assert sorted(p.name for p in (outputs / "exp_old").iterdir()) == ["history.json"]
    assert len(list(current.iterdir())) == 3
