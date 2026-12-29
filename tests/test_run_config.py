import dataclasses

import pytest

from run_config import (
    RESUME_BEST,
    TrainingParams,
    build_command,
    load_history,
    load_params,
    save_params,
)


def test_parameters_survive_a_restart(run):
    assert load_params() == TrainingParams()
    save_params(dataclasses.replace(load_params(), lr=1.5e-4))
    assert load_params().lr == 1.5e-4


def test_a_restart_trains_the_same_model_as_the_first_start():
    params = TrainingParams()
    first, restart = build_command(params), build_command(params, RESUME_BEST)
    assert restart[:len(first)] == first
    assert {"swave.N=128", "swave.H=128", "swave.R=6", "batch_size=1"} <= set(first)


def test_a_new_rate_reaches_the_command_and_stays_in_the_same_folder():
    before = build_command(TrainingParams())
    after = build_command(dataclasses.replace(TrainingParams(), lr=1.5e-4))
    assert "lr=0.0003" in before
    assert "lr=0.00015" in after
    [folder] = [arg for arg in before if arg.startswith("hydra.run.dir=")]
    assert folder in after


def test_more_speakers_than_the_loader_can_read_are_refused():
    with pytest.raises(ValueError, match="speakers must be from 2 to 9"):
        TrainingParams(speakers=10)


def test_load_history(run):
    params = TrainingParams()
    assert load_history(params) == []
    params_dir = run / "outputs" / params.run_name
    params_dir.mkdir(parents=True)
    (params_dir / "history.json").write_text('[{"train": 1.0, "valid": NaN}')
    assert load_history(params) is None  # half written
    (params_dir / "history.json").write_text('[{"train": 1.0, "valid": 2.0}]')
    assert load_history(params) == [{"train": 1.0, "valid": 2.0}]
