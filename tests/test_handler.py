"""
Whole jobs through handler.handler, on the CPU and without the network.

The separation model is a small SWave with random weights, so its tracks are noise.
Whisper, Silero VAD and the RunPod SDK are stand-ins. This checks how the worker puts
the steps together, not how well it separates voices.
"""

import importlib
import sys
import types

import numpy as np
import pytest

from svoice_service import elevenlabs
from svoice_service.audio import decode_audio, encode_audio
from svoice_service.postprocess import normalize_audio

torch = pytest.importorskip("torch")  # the package __init__ of svoice needs it as well

SAMPLE_RATE = 16000
TRACKS = 3


def noise(seed):
    return np.random.default_rng(seed).normal(0, 0.1, SAMPLE_RATE // 2).astype(np.float32)


RECORDING = encode_audio(noise(0), SAMPLE_RATE)


class FakeVad:
    """Calls every window speech."""

    def reset_states(self):
        pass

    def __call__(self, samples, sample_rate):
        return torch.tensor(1.0)


@pytest.fixture
def worker(monkeypatch):
    """The handler module with a model, a VAD and a Whisper that likes later tracks more."""
    for name in ("runpod", "whisper"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.delitem(sys.modules, "handler", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    module = importlib.import_module("handler")
    monkeypatch.setattr(module, "DEVICE", torch.device("cpu"))

    from svoice.models.swave import SWave
    torch.manual_seed(0)
    model = SWave(N=64, L=8, H=4, R=2, C=TRACKS, sr=SAMPLE_RATE, segment=1, input_normalize=False)
    module.model = model.eval()
    module.vad_model = FakeVad()
    module.whisper_model = object()

    calls = iter([-2.0, -1.1, -0.2])  # from unclear to clear

    def transcribe(*args, **kwargs):
        return {"segments": [{"avg_logprob": next(calls), "no_speech_prob": 0.5}]}

    module.whisper.transcribe = transcribe
    yield module
    sys.modules.pop("handler", None)


def run(worker, **job_input):
    return worker.handler({"input": {"audio_base64": RECORDING, **job_input}})


def test_a_job_returns_every_track_with_the_most_confident_one_first(worker):
    result = run(worker)

    mixture = torch.from_numpy(decode_audio(RECORDING, SAMPLE_RATE)).unsqueeze(0)
    with torch.no_grad():
        estimates = worker.model(mixture)[-1][0].numpy()
    expected = [encode_audio(normalize_audio(e), SAMPLE_RATE) for e in reversed(estimates)]
    assert len(set(expected)) == TRACKS

    tracks = result["separated_tracks"]
    assert [t["audio_base64"] for t in tracks] == expected
    assert [t["speaker"] for t in tracks] == [1, 2, 3]
    assert [t["confidence"] for t in tracks] == [0.9, 0.65, 0.4]
    assert all(t["is_main"] and not t["enhanced"] for t in tracks)
    assert (result["num_speakers"], result["main_voices"]) == (3, 3)
    assert result["warnings"] == []
    assert not result["elevenlabs_enabled"]
    assert "identity_matches" not in result


def test_the_last_estimate_is_used(worker):
    # In evaluation mode SWave returns only the last block's estimate, in training mode all.
    first, last = torch.zeros(1, TRACKS, 4), torch.ones(1, TRACKS, 4)
    tracks = worker.run_inference(lambda mixture: torch.stack([first, last]), np.zeros(4))
    assert (tracks == 1).all()


@pytest.mark.parametrize("failure", ["not loaded", "fails on every track"])
def test_without_any_scorer_no_track_is_sent_to_elevenlabs(worker, monkeypatch, failure):
    if failure == "not loaded":
        worker.vad_model = worker.whisper_model = None
    else:
        worker.vad_model = object()  # has no reset_states

        def broken(*args, **kwargs):
            raise RuntimeError

        worker.whisper.transcribe = broken
    sent = []
    monkeypatch.setattr(worker, "ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setattr(elevenlabs.requests, "post", lambda *args, **kwargs: sent.append(args))

    result = run(worker)
    assert sent == []
    assert [(t["confidence"], t["is_main"]) for t in result["separated_tracks"]] == [(0, False)] * 3
    assert "speaker 1: not scored, so not a main voice" in result["warnings"]


def test_one_scorer_is_enough_for_a_main_voice(worker):
    worker.whisper_model = None
    result = run(worker)
    assert result["main_voices"] == 3
    assert result["warnings"] == ["Whisper is not loaded: confidence is computed without it"]


def test_known_voices_are_matched_by_the_position_in_the_answer(worker):
    class FirstSamples:
        """Uses the start of the audio as its embedding, so a track is closest to itself."""

        def encode_batch(self, waveform):
            return waveform[:, :192]

    worker.ecapa_model = FirstSamples()
    second = run(worker)["separated_tracks"][1]["audio_base64"]
    worker.whisper.transcribe = lambda *args, **kwargs: {
        "segments": [{"avg_logprob": -1.0, "no_speech_prob": 0.5}]}  # equal: the model's order

    result = run(worker, identities=[{"name": "Ada", "audio_base64": second},
                                     {"name": "nobody", "audio_base64": "AAAA"}])
    assert result["identity_matches"]["1"] == {"name": "Ada", "similarity": 1.0}
    assert [w for w in result["warnings"] if w.startswith("identity 2: could not be used")]


@pytest.mark.parametrize("job_input, message", [
    ({}, "Provide either"),
    ({"audio_base64": RECORDING, "identities": "Ada"}, "identities"),
    ({"audio_base64": RECORDING, "sample_rate": "fast"}, "sample_rate"),
])
def test_a_wrong_request_gets_an_error(worker, job_input, message):
    result = worker.handler({"input": job_input})
    assert list(result) == ["error"]
    assert message in result["error"]


def test_without_a_checkpoint_every_job_says_so(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "MODEL_PATH", str(tmp_path / "checkpoint.th"))
    worker.model = None
    worker.load_model()
    # The web app looks for the first three words, see svoice-web/lib/server/job-error.ts.
    assert run(worker)["error"].startswith("Model not loaded: no checkpoint at ")


def write_checkpoint(path, layout):
    from svoice.models.swave import SWave
    from svoice.utils import serialize_model

    model = SWave(N=64, L=8, H=4, R=2, C=TRACKS, sr=SAMPLE_RATE, segment=1, input_normalize=False)
    if layout == "train.py":
        torch.save({"model": serialize_model(model), "best_state": None}, path)
    else:
        torch.save({"model": model}, path)  # a pickled module: loading it runs code


def test_a_train_py_checkpoint_loads_safely(worker, monkeypatch, tmp_path):
    path = tmp_path / "checkpoint.th"
    write_checkpoint(path, "train.py")
    monkeypatch.setattr(worker, "MODEL_PATH", str(path))
    worker.model = None
    worker.load_model()
    assert worker.model_error is None
    assert len(run(worker)["separated_tracks"]) == TRACKS


def test_a_pickled_module_is_refused_unless_allowed(worker, monkeypatch, tmp_path):
    path = tmp_path / "checkpoint.th"
    write_checkpoint(path, "pickled module")
    monkeypatch.setattr(worker, "MODEL_PATH", str(path))
    worker.model = None
    worker.load_model()
    assert worker.model is None
    assert "could not be read" in worker.model_error

    monkeypatch.setattr(worker, "ALLOW_UNSAFE_CHECKPOINT", True)
    worker.load_model()
    assert worker.model_error is None
    assert worker.model is not None
