import http.client
import json
import math
import subprocess
import sys
import threading
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer

import pytest

import metrics_server
import run_config
import training_dashboard as dashboard


@pytest.fixture
def server(run, monkeypatch):
    monkeypatch.setattr(metrics_server, "TOKEN", "secret")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), metrics_server.MetricsHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def get(server, path, token=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request("GET", path, headers={"Authorization": f"Bearer {token}"} if token else {})
    response = connection.getresponse()
    return response.status, response.read()


def test_only_health_answers_without_the_token(server):
    assert get(server, "/health") == (200, b"ok")
    for path in ("/api/metrics", "/download/checkpoint.th", "/"):
        assert get(server, path)[0] == 401
        assert get(server, path, token="wrong")[0] == 401


def test_it_does_not_start_without_a_token(monkeypatch):
    monkeypatch.setattr(metrics_server, "TOKEN", "")
    with pytest.raises(SystemExit, match="TRAINING_METRICS_TOKEN"):
        metrics_server.main()


def test_metrics_before_and_during_a_run(server, run):
    assert json.loads(get(server, "/api/metrics", "secret")[1])["status"] == "waiting"

    run_dir = run_config.load_params().run_dir
    run_dir.mkdir(parents=True)
    history = [{"train": 3.0, "valid": 2.0}, {"train": math.nan, "valid": math.nan}]
    (run_dir / "history.json").write_text(json.dumps(history))
    (run_dir / "checkpoint.th").write_bytes(b"weights")

    metrics = json.loads(get(server, "/api/metrics", "secret")[1])
    assert metrics["status"] == "stopped"  # there is a history, but no process
    assert (metrics["current_epoch"], metrics["valid_loss"], metrics["best_loss"]) == (2, 2.0, 2.0)
    assert metrics["history"][1] == {"train": None, "valid": None}
    assert [f["name"] for f in metrics["downloadable_files"]] == ["checkpoint.th", "history.json"]


def test_downloads(server, run):
    assert get(server, "/download/checkpoint.th", "secret")[0] == 404
    assert get(server, "/download/../../train.py", "secret")[0] == 400
    run_dir = run_config.load_params().run_dir
    run_dir.mkdir(parents=True)
    (run_dir / "checkpoint.th").write_bytes(b"weights")
    assert get(server, "/download/checkpoint.th", "secret") == (200, b"weights")


def test_dataset_progress():
    lines = ["2%|▏  | 309/20000 [53:38<55:42:02, 10.18s/it]", "some other output"]
    assert metrics_server.dataset_progress(lines) == "2%, 309/20000, ETA 55:42:02"
    assert metrics_server.dataset_progress(["nothing here"]) == ""


# ── The local dashboard ──────────────────────────────────────

def test_dashboard_reads_the_answer_of_the_machine():
    sections = dashboard.split_sections(
        'a login banner\n@@gpu\nTesla L4, 61, 98, 9000, 23034\n@@params\n{"epochs": 200, '
        '"lr": 0.00015}\n@@process\nSs   python train.py epochs=200\n'
        '@@history\n[{"train": 2.0,\n "valid": 1.5}]\n@@log\nEpoch 1\n@@dataset\n'
    )
    summary = dashboard.summarize(sections)
    assert summary["status"] == "training"
    assert summary["gpu_name"] == "Tesla L4"
    assert summary["gpu_util"] == 98
    assert (summary["current_epoch"], summary["total_epochs"]) == (1, 200)
    assert (summary["best_loss"], summary["lr"]) == (1.5, 0.00015)
    assert summary["log_tail"] == ["Epoch 1"]


PROCESS = "Ss   python train.py epochs=2"
EPOCH = {"train": 2.0, "valid": 1.5}


@pytest.mark.parametrize("epochs, process, log, dataset, expected", [
    (1, PROCESS, "Epoch 1", "", "training"),
    (0, PROCESS, "", "", "training (first epoch)"),
    (1, "", "Epoch 1", "", "stopped"),                      # it crashed
    (1, "Z    (python)", "Epoch 1", "", "stopped"),
    (2, "", "Epoch 2", "", "complete"),
    (0, "", "", "2%|x  | 309/20000 [53:38<55:42:02, 10.18s/it]",
     "generating dataset (2%, 309/20000, ETA 55:42:02)"),
    (0, "", "", "", "waiting"),
])
def test_dashboard_status(epochs, process, log, dataset, expected):
    summary = dashboard.summarize({
        "params": '{"epochs": 2}', "process": process, "log": log, "dataset": dataset,
        "history": json.dumps([EPOCH] * epochs),
    })
    assert summary["status"] == expected


def test_dashboard_does_not_call_a_run_complete_without_its_parameters():
    assert dashboard.summarize({"history": json.dumps([EPOCH])})["status"] == "stopped"


def test_dashboard_script_on_a_folder_like_the_machine_has(tmp_path):
    run_dir = tmp_path / "outputs" / "exp_watched"
    run_dir.mkdir(parents=True)
    (tmp_path / "outputs" / "watchdog").mkdir()
    (tmp_path / "outputs" / "watchdog" / "training_params.json").write_text('{"epochs": 200}')
    (run_dir / "history.json").write_text('[{"train": 2.0, "valid": 1.5}]')
    (run_dir / "trainer.log").write_text("Epoch 1")
    script = dashboard.REMOTE_SCRIPT.format(folder=tmp_path)

    def look():
        output = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout
        return dashboard.summarize(dashboard.split_sections(output))

    summary = look()
    assert (summary["current_epoch"], summary["total_epochs"]) == (1, 200)
    assert summary["log_tail"] == ["Epoch 1"]
    assert summary["status"] == "stopped"  # there is no process id

    (tmp_path / "train.py").write_text("import time; time.sleep(60)")
    process = subprocess.Popen([sys.executable, "train.py"], cwd=tmp_path)
    try:
        (tmp_path / "outputs" / "watchdog" / "train.pid").write_text(str(process.pid))
        assert look()["status"] == "training"
    finally:
        process.kill()
        process.wait()
    assert look()["status"] == "stopped"


def test_dashboard_before_there_is_anything_to_read():
    summary = dashboard.summarize({"gpu": "", "history": "[{"})
    assert summary["current_epoch"] == 0
    assert summary["best_loss"] is None


def test_epoch_clock_needs_two_finished_epochs():
    clock, start = dashboard.EpochClock(), datetime(2026, 2, 13)
    for epoch, minutes in [(7, 0), (8, 5), (8, 15)]:
        clock.see(epoch, start + timedelta(minutes=minutes))
        assert clock.finish_time(10) is None
    clock.see(9, start + timedelta(minutes=35))
    assert clock.finish_time(10) == start + timedelta(minutes=65)
