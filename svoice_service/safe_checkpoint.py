"""
Reads an svoice checkpoint without running code from the file.

train.py saves checkpoints with pickle, and a pickle can name any function and
have it called while it is being read. torch's own protection
(weights_only=True) refuses these files, because they also hold configuration
objects and a reference to the model class.

This loader reads them another way. Tensors and plain containers are built as
usual. Every other name in the file becomes a stand-in that ignores what it is
given, and the model is built from the SWave class in this repository.

handler.py does not use it: the worker also accepts whole pickled modules, which
cannot be read this way.
"""

import collections
import logging
import pickle
import types

logger = logging.getLogger(__name__)

SAFE_BUILTINS = {
    t.__name__: t
    for t in (dict, list, tuple, set, frozenset, str, int, float, complex, bool)
}
SAFE_TORCH_UTILS = {"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_parameter"}

MODEL_CLASS = ("svoice.models.swave", "SWave")


class StandIn:
    """Takes the place of an object the loader will not build. Keeps nothing."""

    def __init__(self, *args, **kwargs):
        pass

    # The calls that the pickle format makes to fill an object.
    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass

    def append(self, value):
        pass

    def extend(self, values):
        pass

    def add(self, value):
        pass


class RestrictedUnpickler(pickle.Unpickler):
    """Looks up names in a short list instead of importing what the file asks for."""

    def find_class(self, module, name):
        if module in ("builtins", "__builtin__") and name in SAFE_BUILTINS:
            return SAFE_BUILTINS[name]
        if module == "collections" and name in ("OrderedDict", "defaultdict"):
            return getattr(collections, name)
        if module == "torch._utils" and name in SAFE_TORCH_UTILS:
            import torch
            return getattr(torch._utils, name)
        logger.info("Not loaded from the checkpoint: %s.%s", module, name)
        return type(name, (StandIn,), {"__module__": module})


def _pickle_module():
    """What torch.load expects as pickle_module, with the restricted unpickler in it."""
    module = types.ModuleType("restricted_pickle")
    module.Unpickler = RestrictedUnpickler
    module.load = lambda file, **kwargs: RestrictedUnpickler(file, **kwargs).load()
    module.UnpicklingError = pickle.UnpicklingError
    return module


def read_checkpoint(path) -> dict:
    """The contents of a checkpoint file, with stand-ins for everything not on the list."""
    import torch

    # torch.load hands a TorchScript archive to another loader, whatever the
    # pickle module is. An svoice checkpoint never is one.
    with open(path, "rb") as file:
        is_zip = file.read(4) == b"PK\x03\x04"
    if is_zip and "constants.pkl" in torch._C.PyTorchFileReader(str(path)).get_all_records():
        raise ValueError("this is a TorchScript archive, not an svoice checkpoint")

    # weights_only=False selects the pickle module given here, not Python's own.
    contents = torch.load(
        path, map_location="cpu", pickle_module=_pickle_module(), weights_only=False,
    )
    if not isinstance(contents, dict):
        raise ValueError("this is not a checkpoint written by train.py")
    return contents


def load_model(path):
    """The SWave model from a checkpoint written by train.py, on the CPU, in eval mode."""
    from svoice.models.swave import SWave
    from svoice.utils import deserialize_model

    contents = read_checkpoint(path)
    package = contents.get("model")
    model_class = package.get("class") if isinstance(package, dict) else None
    named = (getattr(model_class, "__module__", None), getattr(model_class, "__name__", None))
    if named != MODEL_CLASS:
        raise ValueError("the checkpoint does not hold an SWave model")

    model = deserialize_model({**package, "class": SWave})
    if contents.get("best_state") is not None:
        model.load_state_dict(contents["best_state"])
    return model.eval()
