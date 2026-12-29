import pytest

import run_config


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Points the training helpers at an empty folder instead of this repository."""
    state = tmp_path / "outputs" / "watchdog"
    monkeypatch.setattr(run_config, "REPO_DIR", tmp_path)
    monkeypatch.setattr(run_config, "STATE_DIR", state)
    for name in ("PARAMS_FILE", "ALERTS_FILE", "MEMORY_FILE", "PID_FILE", "WATCHDOG_LOG",
                 "TRAIN_LOG", "DATASET_LOG"):
        monkeypatch.setattr(run_config, name, state / getattr(run_config, name).name)
    return tmp_path
