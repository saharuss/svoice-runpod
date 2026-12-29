"""
The one place that holds the training parameters and the paths of the run.

The watchdog's first start and every restart read the parameters from
training_params.json in the state folder, and a learning-rate cut is written
back to it. The file is created with the defaults below the first time it is
needed; edit it to train with something else.

    python training/run_config.py            # print the parameters and the command
    python training/run_config.py speakers   # print one parameter
"""

import dataclasses
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_DIR = Path(os.environ.get("SVOICE_DIR") or Path(__file__).resolve().parent.parent)
STATE_DIR = Path(os.environ.get("SVOICE_STATE_DIR") or REPO_DIR / "outputs" / "watchdog")

PARAMS_FILE = STATE_DIR / "training_params.json"
ALERTS_FILE = STATE_DIR / "watchdog_alerts.json"
MEMORY_FILE = STATE_DIR / "watchdog_memory.json"
PID_FILE = STATE_DIR / "train.pid"
WATCHDOG_LOG = STATE_DIR / "watchdog.log"
TRAIN_LOG = STATE_DIR / "train_output.log"
DATASET_LOG = STATE_DIR / "upgrade.log"

# svoice/data/data.py finds the targets with the pattern s[0-9].json, so it does
# not see an s10.json and the loss then fails on the missing source.
MAX_SPEAKERS = 9

# How to continue from checkpoint.th (see Solver._reset in svoice/solver.py).
RESUME_LAST = "last"  # the last epoch, with the state of the optimizer
RESUME_BEST = "best"  # the best epoch, with a new optimizer


@dataclass(frozen=True)
class TrainingParams:
    run_name: str = "exp_watched"
    speakers: int = 9
    sample_rate: int = 16000
    segment: float = 2
    N: int = 128
    L: int = 8
    H: int = 128
    R: int = 6
    epochs: int = 200
    lr: float = 3e-4
    batch_size: int = 1
    num_workers: int = 6
    eval_every: int = 5
    dataset: str = "egs/dataset"  # tr/, vl/, ts/ and samples.json, from upgrade_training.sh

    def __post_init__(self):
        if not 2 <= self.speakers <= MAX_SPEAKERS:
            raise ValueError(f"speakers must be from 2 to {MAX_SPEAKERS}, not {self.speakers}")

    @property
    def run_dir(self) -> Path:
        return REPO_DIR / "outputs" / self.run_name


def write_json(path: Path, data) -> None:
    """Write a file in one step, so that a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)


def save_params(params: TrainingParams) -> None:
    write_json(PARAMS_FILE, dataclasses.asdict(params))


def load_params() -> TrainingParams:
    if not PARAMS_FILE.exists():
        save_params(TrainingParams())
    return TrainingParams(**json.loads(PARAMS_FILE.read_text()))


def build_command(params: TrainingParams, resume: str = RESUME_LAST) -> list:
    """
    The command line that starts or continues the run.

    The output folder is fixed. By default train.py puts the changed parameters
    in the folder name, so a new learning rate would start a new run from zero.

    train.py's own schedulers are off (lr_sched=none): the watchdog is the only
    thing that changes the rate, so the rate in the parameter file is the real one.
    """
    command = [
        sys.executable, "train.py",
        f"sample_rate={params.sample_rate}",
        f"segment={params.segment}",
        f"swave.N={params.N}",
        f"swave.L={params.L}",
        f"swave.H={params.H}",
        f"swave.R={params.R}",
        f"swave.C={params.speakers}",
        f"epochs={params.epochs}",
        f"lr={params.lr}",
        "lr_sched=none",
        f"batch_size={params.batch_size}",
        f"num_workers={params.num_workers}",
        f"eval_every={params.eval_every}",
        f"dset.train={params.dataset}/tr",
        f"dset.valid={params.dataset}/vl",
        f"dset.test={params.dataset}/ts",
        f"dset.mix_json={params.dataset}/samples.json",
        "checkpoint=True",
        f"hydra.run.dir=outputs/{params.run_name}",
    ]
    if resume == RESUME_BEST:
        # A plain resume loads the optimizer, and the old learning rate with it.
        # This way the weights and the history come from the checkpoint and the
        # rate comes from the command line.
        command += ["restart=True", "continue_from=checkpoint.th", "continue_best=True"]
    return command


def load_history(params: TrainingParams):
    """The metrics of each finished epoch. [] before the first, None if unreadable now."""
    path = params.run_dir / "history.json"
    try:
        history = json.loads(path.read_text())
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        return None  # train.py writes the file in place: it may be half written
    return history if isinstance(history, list) else None


if __name__ == "__main__":
    current = load_params()
    if len(sys.argv) > 1:
        print(getattr(current, sys.argv[1]))
    else:
        print(json.dumps(dataclasses.asdict(current), indent=2))
        print(" ".join(build_command(current)))
