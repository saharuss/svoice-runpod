"""
What the watchdog does, decided from what it sees. No files, processes or clock here.

decide() takes one observation and the memory of earlier ones, and returns the
actions to take and the new memory. training_watchdog.py carries them out.
"""

import math
from dataclasses import dataclass, replace

from run_config import RESUME_BEST, RESUME_LAST

START = "start"            # start training, or start it again after a crash
CUT_RATE = "cut_rate"      # lower the learning rate and continue from the best epoch
STOP = "stop"              # end training and the watchdog
CLEAN = "clean"            # the disk is filling up
WARN = "warn"              # tell the user, change nothing

DIVERGED_LOSS = 1e6        # a loss this large counts as diverged, like NaN


@dataclass(frozen=True)
class Limits:
    total_epochs: int
    plateau_epochs: int = 30         # epochs without improvement before a cut
    plateau_min_gain: float = 0.001  # a smaller drop in loss does not count as improvement
    max_lr_cuts: int = 3
    max_restarts: int = 3            # in a row, without a finished epoch in between
    convergence_epoch: int = 50      # check once that the run is learning at all
    convergence_min_gain: float = 0.05
    disk_pct: int = 85


@dataclass(frozen=True)
class Observation:
    history: list            # one dict per finished epoch, with "train" and "valid"
    running: bool            # is the training process alive
    disk_pct: int = 0


@dataclass(frozen=True)
class Memory:
    launched: bool = False
    epochs_seen: int = 0
    restarts: int = 0            # since the last finished epoch
    lr_cuts: int = 0
    last_cut_epoch: int = -1
    plateau_from: int = 0        # epochs before this one belong to an earlier plateau
    convergence_checked: bool = False
    disk_reported: bool = False
    stopped: str = ""            # why the run was stopped, if it was


@dataclass(frozen=True)
class Action:
    kind: str
    reason: str
    resume: str = RESUME_LAST


def is_diverged(loss) -> bool:
    return loss is None or not math.isfinite(loss) or abs(loss) > DIVERGED_LOSS


def best_valid(history: list):
    """Lowest validation loss, or None if no epoch has a usable one."""
    losses = [h.get("valid") for h in history]
    return min((loss for loss in losses if not is_diverged(loss)), default=None)


def is_plateau(history: list, start: int, limits: Limits) -> bool:
    """No improvement in the last plateau_epochs, all of them at or after `start`."""
    if len(history) - start < limits.plateau_epochs:
        return False
    older = best_valid(history[:-limits.plateau_epochs])
    recent = best_valid(history[-limits.plateau_epochs:])
    if older is None:
        return False
    return recent is None or older - recent < limits.plateau_min_gain


def is_learning(history: list, limits: Limits) -> bool:
    first, best = history[0].get("valid"), best_valid(history)
    if best is None or is_diverged(first):
        return best is not None
    return first == 0 or (first - best) / abs(first) >= limits.convergence_min_gain


def _cut_or(limit_action: str, reason: str, memory: Memory, limits: Limits):
    """Cut the rate, or take limit_action when it was already cut max_lr_cuts times."""
    memory = replace(memory, plateau_from=memory.epochs_seen)
    if memory.lr_cuts < limits.max_lr_cuts:
        memory = replace(memory, launched=True, lr_cuts=memory.lr_cuts + 1,
                         last_cut_epoch=memory.epochs_seen)
        return Action(CUT_RATE, reason, RESUME_BEST), memory
    return Action(limit_action, f"{reason}, after {memory.lr_cuts} learning-rate cuts"), memory


def _training_action(seen: Observation, new_epoch: bool, memory: Memory, limits: Limits):
    """The one action, or None, that concerns the training process."""
    epochs = len(seen.history)

    if epochs >= limits.total_epochs:
        # While the process is still there, it is saving the last checkpoint.
        done = None if seen.running else Action(STOP, f"training finished, {epochs} epochs")
        return done, memory

    # The loss is judged once per finished epoch, never twice on the same history.
    if new_epoch:
        latest = seen.history[-1]
        if is_diverged(latest.get("train")) or is_diverged(latest.get("valid")):
            reason = f"the loss diverged in epoch {epochs}"
            if best_valid(seen.history) is None:
                return Action(STOP, f"{reason} and there is no good epoch to go back to"), memory
            return _cut_or(STOP, reason, memory, limits)
        if is_plateau(seen.history, memory.plateau_from, limits):
            reason = f"no improvement in {limits.plateau_epochs} epochs"
            action, memory = _cut_or(WARN, reason, memory, limits)
            if action.kind == CUT_RATE or seen.running:
                return action, memory
            # A warning can wait: the process is gone, so start it again below.

    if seen.running:
        return None, replace(memory, launched=True)
    if not memory.launched:
        return Action(START, "first start"), replace(memory, launched=True)
    if memory.restarts >= limits.max_restarts:
        reason = f"training ended {memory.restarts + 1} times in a row without finishing an epoch"
        return Action(STOP, reason), memory

    # Until an epoch is finished after a cut, checkpoint.th still holds the old rate.
    resume = RESUME_BEST if memory.last_cut_epoch == epochs else RESUME_LAST
    memory = replace(memory, restarts=memory.restarts + 1)
    return Action(START, f"the training process ended after epoch {epochs}", resume), memory


def decide(seen: Observation, memory: Memory, limits: Limits):
    """Returns (actions, new memory)."""
    if memory.stopped:
        return [Action(STOP, memory.stopped)], memory

    epochs = len(seen.history)
    new_epoch = epochs > memory.epochs_seen
    memory = replace(memory, epochs_seen=epochs, restarts=0 if new_epoch else memory.restarts)

    action, memory = _training_action(seen, new_epoch, memory, limits)
    actions = [action] if action else []
    if action and action.kind == STOP:
        return actions, replace(memory, stopped=action.reason)

    if epochs >= limits.convergence_epoch and not memory.convergence_checked:
        memory = replace(memory, convergence_checked=True)
        if not is_learning(seen.history, limits):
            actions.append(Action(WARN, (
                f"the validation loss improved by less than {limits.convergence_min_gain:.0%} "
                f"in {epochs} epochs; fewer speakers may work better")))

    # Reported once each time the limit is crossed, not at every check.
    disk_full = seen.disk_pct >= limits.disk_pct
    if disk_full and not memory.disk_reported:
        actions.append(Action(CLEAN, f"the disk is {seen.disk_pct}% full"))
    return actions, replace(memory, disk_reported=disk_full)
