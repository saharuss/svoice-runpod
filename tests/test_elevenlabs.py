"""The optional ElevenLabs step. No test here reaches the network."""

import numpy as np
import pytest
import requests

from svoice_service import elevenlabs
from svoice_service.audio import encode_wav

SR = 16000
AUDIO = np.full(1600, 0.25, dtype=np.float32)


class FakeResponse:
    def __init__(self, status_code=200, content=b"", body=None):
        self.status_code, self.content, self._body = status_code, content, body

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


ISOLATED = FakeResponse(content=encode_wav(np.full(1600, 0.5), SR))
TRANSCRIPT = FakeResponse(body={
    "text": " Hello there ",
    "words": [
        {"type": "word", "text": "Hello", "start": 0.12345, "end": 0.5},
        {"type": "spacing", "text": " ", "start": 0.5, "end": 0.6},
        {"type": "word", "text": "there", "start": None, "end": 0.9},
    ],
})


@pytest.fixture
def service(monkeypatch):
    """Replaces requests.post. Set answers per endpoint; calls are recorded."""
    class Service:
        answers = {"audio-isolation": ISOLATED, "speech-to-text": TRANSCRIPT}
        calls = []

    fake = Service()
    fake.answers, fake.calls = dict(Service.answers), []

    def post(url, headers, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        fake.calls.append((endpoint, headers["xi-api-key"]))
        answer = fake.answers[endpoint]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(requests, "post", post)
    return fake


def make_tracks():
    return [
        {"speaker": 1, "is_main": True, "audio_np": AUDIO},
        {"speaker": 2, "is_main": False, "audio_np": AUDIO},
    ]


def test_without_a_key_nothing_is_sent_and_the_tracks_are_unchanged(service):
    tracks = make_tracks()
    assert elevenlabs.enhance_main_voices(tracks, SR, api_key="") == []
    assert service.calls == []
    for track in tracks:
        assert track["audio_np"] is AUDIO
        assert track["enhanced"] is False
        assert track["transcription"] == {"text": "", "words": []}
    # The main voice was decided before this step and stays a main voice.
    assert [t["is_main"] for t in tracks] == [True, False]


def test_with_a_key_only_main_voices_are_sent(service):
    tracks = make_tracks()
    assert elevenlabs.enhance_main_voices(tracks, SR, api_key="k") == []
    assert service.calls == [("audio-isolation", "k"), ("speech-to-text", "k")]
    assert tracks[0]["enhanced"] is True
    np.testing.assert_allclose(tracks[0]["audio_np"], 0.5, atol=1e-4)
    assert tracks[0]["transcription"] == {
        "text": "Hello there",
        "words": [
            {"text": "Hello", "start": 0.123, "end": 0.5},
            {"text": "there", "start": 0.0, "end": 0.9},
        ],
    }
    assert tracks[1]["enhanced"] is False


def test_failed_isolation_is_reported_and_the_track_is_still_transcribed(service):
    service.answers["audio-isolation"] = FakeResponse(status_code=401)
    tracks = make_tracks()
    warnings = elevenlabs.enhance_main_voices(tracks, SR, api_key="k")
    assert warnings == ["speaker 1: voice isolation failed (HTTP 401)"]
    assert tracks[0]["audio_np"] is AUDIO
    assert tracks[0]["enhanced"] is False
    assert tracks[0]["transcription"]["text"] == "Hello there"


@pytest.mark.parametrize("answer, reason", [
    (requests.Timeout("details that are not passed on"), "Timeout"),
    (FakeResponse(status_code=500), "HTTP 500"),
    (FakeResponse(body=None), "the response could not be read"),
    (FakeResponse(body=["unexpected"]), "the response could not be read"),
])
def test_failed_transcription_is_reported(service, answer, reason):
    service.answers["speech-to-text"] = answer
    tracks = make_tracks()
    warnings = elevenlabs.enhance_main_voices(tracks, SR, api_key="k")
    assert warnings == [f"speaker 1: transcription failed ({reason})"]
    assert tracks[0]["enhanced"] is True
    assert tracks[0]["transcription"] == {"text": "", "words": []}
