import math

import pytest

from run_config import RESUME_BEST, RESUME_LAST
from watchdog_rules import (
    CLEAN,
    CUT_RATE,
    START,
    STOP,
    WARN,
    Limits,
    Memory,
    Observation,
    decide,
)

LIMITS = Limits(total_epochs=200, plateau_epochs=5, max_lr_cuts=2, max_restarts=2,
                convergence_epoch=1000)


def improving(epochs, start=10.0):
    return [{"train": start - i, "valid": start - i} for i in range(epochs)]


def flat(epochs, value=1.0):
    return [{"train": value, "valid": value} for _ in range(epochs)]


NAN_EPOCH = {"train": math.nan, "valid": math.nan}


class Run:
    """Feeds a sequence of observations to decide() and keeps the memory, like the watchdog."""

    def __init__(self, limits=LIMITS, memory=None):
        self.limits, self.memory = limits, memory or Memory()

    def see(self, history, running=True, disk_pct=0):
        seen = Observation(history=history, running=running, disk_pct=disk_pct)
        actions, self.memory = decide(seen, self.memory, self.limits)
        return actions

    def kinds(self, *args, **kwargs):
        return [action.kind for action in self.see(*args, **kwargs)]


# ── Starting and restarting ──────────────────────────────────

def test_first_start():
    run = Run()
    [action] = run.see([], running=False)
    assert (action.kind, action.resume) == (START, RESUME_LAST)
    assert run.see([]) == []


def test_a_healthy_run_is_left_alone():
    run = Run()
    for epochs in range(1, 20):
        assert run.see(improving(epochs)) == []


def test_a_crash_in_the_middle_of_an_epoch_is_restarted():
    run = Run()
    run.see(improving(3))
    # Nothing new in the history: the process died before it finished epoch 4.
    [action] = run.see(improving(3), running=False)
    assert (action.kind, action.resume) == (START, RESUME_LAST)


def test_a_crash_in_the_first_epoch_is_restarted():
    run = Run()
    run.see([], running=False)
    run.see([])
    assert run.kinds([], running=False) == [START]


def test_a_crash_right_after_an_epoch_is_restarted():
    run = Run()
    run.see(improving(3))
    assert run.kinds(improving(4), running=False) == [START]


def test_repeated_crashes_without_progress_stop_the_run():
    run = Run()
    run.see(improving(3))
    assert run.kinds(improving(3), running=False) == [START]
    assert run.kinds(improving(3), running=False) == [START]
    assert run.kinds(improving(3), running=False) == [STOP]
    # It stays stopped, also when the watchdog itself is started again.
    assert run.kinds(improving(3), running=False) == [STOP]


def test_a_finished_epoch_resets_the_crash_counter():
    run = Run()
    for epochs in range(3, 10):
        assert run.kinds(improving(epochs), running=False) == [START]


def test_a_finished_run_stops_once_the_process_is_gone():
    run = Run(Limits(total_epochs=5))
    assert run.see(improving(5), running=True) == []
    [action] = run.see(improving(5), running=False)
    assert action.kind == STOP
    assert "finished" in action.reason


# ── Learning rate ────────────────────────────────────────────

def test_plateau_cuts_the_rate_and_goes_back_to_the_best_epoch():
    run = Run()
    history = improving(5) + flat(4, value=6.0)
    assert run.see(history) == []
    [action] = run.see(history + flat(1, value=6.0))
    assert (action.kind, action.resume) == (CUT_RATE, RESUME_BEST)


def test_plateau_does_not_fire_again_on_the_same_history():
    run = Run()
    history = flat(6)
    assert run.kinds(history) == [CUT_RATE]
    for _ in range(10):
        assert run.kinds(history) == []


def test_after_a_cut_the_new_rate_gets_a_full_window():
    run = Run()
    fired = [epochs for epochs in range(1, 30) if CUT_RATE in run.kinds(flat(epochs))]
    # The first window needs an older epoch to compare with, hence 6 and not 5.
    assert fired == [6, 11]


def test_plateau_after_the_last_cut_only_warns():
    run = Run(memory=Memory(launched=True, lr_cuts=2))
    assert run.kinds(flat(6)) == [WARN]
    assert run.kinds(flat(6)) == []


def test_a_crash_before_the_first_epoch_at_the_new_rate_keeps_the_cut():
    run = Run()
    assert run.kinds(flat(6)) == [CUT_RATE]
    # checkpoint.th still holds the optimizer with the old rate.
    [action] = run.see(flat(6), running=False)
    assert (action.kind, action.resume) == (START, RESUME_BEST)
    run.see(flat(7))
    [action] = run.see(flat(7), running=False)
    assert (action.kind, action.resume) == (START, RESUME_LAST)


@pytest.mark.parametrize("bad", [
    NAN_EPOCH,
    {"train": math.inf, "valid": 1.0},
    {"train": 1.0, "valid": -math.inf},
    {"train": 1.0, "valid": 1e7},
    {"train": 1.0, "valid": None},
])
def test_a_diverged_loss_cuts_the_rate_once(bad):
    run = Run()
    history = improving(3) + [bad]
    [action] = run.see(history)
    assert (action.kind, action.resume) == (CUT_RATE, RESUME_BEST)
    assert run.see(history) == []


def test_divergence_after_the_last_cut_stops():
    run = Run(memory=Memory(launched=True, lr_cuts=2))
    assert run.kinds(improving(3) + [NAN_EPOCH]) == [STOP]


def test_divergence_without_a_good_epoch_stops():
    assert Run().kinds([NAN_EPOCH]) == [STOP]


# ── Warnings and disk ────────────────────────────────────────

def test_a_run_that_does_not_learn_is_reported_once():
    run = Run(Limits(total_epochs=200, convergence_epoch=10, convergence_min_gain=0.05))
    slow = [{"train": 1, "valid": 1 - 0.002 * i} for i in range(12)]
    assert run.kinds(slow[:9]) == []
    assert run.kinds(slow[:10]) == [WARN]
    assert run.kinds(slow[:11]) == []


def test_a_run_that_learns_is_not_reported():
    run = Run(Limits(total_epochs=200, convergence_epoch=10))
    assert run.kinds(improving(10)) == []


def test_a_full_disk_is_reported_when_the_limit_is_crossed():
    run = Run()
    assert run.kinds([], disk_pct=84) == []
    assert run.kinds([], disk_pct=85) == [CLEAN]
    assert run.kinds([], disk_pct=90) == []
    assert run.kinds([], disk_pct=70) == []
    assert run.kinds([], disk_pct=86) == [CLEAN]


def test_a_full_disk_does_not_hide_a_crash():
    run = Run()
    run.see(improving(2))
    assert run.kinds(improving(2), running=False, disk_pct=95) == [START, CLEAN]
