import collections
import os
import pickle

import pytest

from svoice_service import safe_checkpoint
from svoice_service.safe_checkpoint import RestrictedUnpickler, StandIn


class RunsOnLoad:
    """A pickle of this calls function(*args) in any ordinary loader."""

    def __init__(self, function, *args):
        self.call = (function, args)

    def __reduce__(self):
        return self.call


def restricted_loads(data, tmp_path):
    file = tmp_path / "data.pkl"
    file.write_bytes(data)
    with open(file, "rb") as handle:
        return RestrictedUnpickler(handle).load()


@pytest.mark.parametrize("protocol", [2, 4])
def test_a_function_named_in_the_file_is_not_called(tmp_path, protocol):
    target = tmp_path / "made-by-the-pickle"
    data = pickle.dumps({"a": RunsOnLoad(os.mkdir, str(target)), "epoch": 31}, protocol)

    loaded = restricted_loads(data, tmp_path)
    assert isinstance(loaded["a"], StandIn)
    assert loaded["epoch"] == 31
    assert not target.exists()

    pickle.loads(data)  # the same bytes do harm in an ordinary loader
    assert target.exists()


@pytest.mark.parametrize("function, args", [(eval, ("1 + 1",)), (getattr, ("", "join"))])
def test_dangerous_builtins_become_stand_ins(tmp_path, function, args):
    data = pickle.dumps(RunsOnLoad(function, *args))
    assert isinstance(restricted_loads(data, tmp_path), StandIn)


@pytest.mark.parametrize("protocol", [2, 4])
def test_plain_containers_survive(tmp_path, protocol):
    value = {
        "history": [{"train": -1.5, "valid": -2.0}],
        "state": collections.OrderedDict(a=(1, 2)),
        "seen": {1, 2},
        "groups": collections.defaultdict(dict, {"x": {}}),
    }
    assert restricted_loads(pickle.dumps(value, protocol), tmp_path) == value


class Settings(dict):
    """Stands for a configuration class that the loader does not know."""


class Items(list):
    pass


def test_unknown_containers_are_dropped_and_do_not_stop_the_load(tmp_path):
    data = pickle.dumps({"args": Settings(lr=1), "items": Items([1, 2]), "epoch": 3})
    loaded = restricted_loads(data, tmp_path)
    assert isinstance(loaded["args"], StandIn) and isinstance(loaded["items"], StandIn)
    assert loaded["epoch"] == 3


# ── With torch, on files that torch wrote ────────────────────

def small_model():
    from svoice.models.swave import SWave
    return SWave(N=8, L=8, H=4, R=1, C=3, sr=8000, segment=1, input_normalize=False)


@pytest.mark.parametrize("zip_format", [True, False])
def test_a_checkpoint_loads_and_its_payload_does_not_run(tmp_path, zip_format):
    torch = pytest.importorskip("torch")
    from svoice.utils import copy_state, serialize_model

    model = small_model()
    package = serialize_model(model)
    best_state = copy_state(model.state_dict())
    package["state"] = {name: value + 1 for name, value in best_state.items()}
    target = tmp_path / "made-by-the-pickle"
    path = tmp_path / "checkpoint.th"
    torch.save(
        {"model": package, "best_state": best_state, "args": Settings(lr=1),
         "extra": RunsOnLoad(os.mkdir, str(target))},
        path, _use_new_zipfile_serialization=zip_format,
    )

    loaded = safe_checkpoint.load_model(path)
    assert not target.exists()
    assert not loaded.training
    for name, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)


def test_other_files_are_refused(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "other.th"

    torch.save({"model": {"class": RunsOnLoad, "args": (), "kwargs": {}, "state": {}}}, path)
    with pytest.raises(ValueError, match="SWave"):
        safe_checkpoint.load_model(path)

    torch.save([1, 2], path)
    with pytest.raises(ValueError, match="train.py"):
        safe_checkpoint.load_model(path)

    torch.jit.save(torch.jit.script(torch.nn.Linear(1, 1)), path)
    with pytest.raises(ValueError, match="TorchScript"):
        safe_checkpoint.load_model(path)
