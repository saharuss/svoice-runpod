"""
The optional ElevenLabs step: voice isolation, then transcription.

With an API key, every main voice is sent to ElevenLabs. Without one, nothing
leaves the worker and the tracks keep the model's own output. A failed call
never fails the job: the track stays as it was and a warning is recorded.
"""

import logging

import numpy as np
import requests

from svoice_service.audio import decode_audio_bytes, encode_wav

logger = logging.getLogger("svoice-handler")

BASE_URL = "https://api.elevenlabs.io/v1"
TIMEOUT_SECONDS = 60


class ElevenLabsError(Exception):
    """A call failed. The message is safe to log and to return: it holds no audio or text."""


def _post(path: str, api_key: str, **kwargs) -> requests.Response:
    try:
        resp = requests.post(
            f"{BASE_URL}/{path}",
            headers={"xi-api-key": api_key},
            timeout=TIMEOUT_SECONDS,
            **kwargs,
        )
    except requests.RequestException as e:
        raise ElevenLabsError(type(e).__name__) from e
    if resp.status_code != 200:
        raise ElevenLabsError(f"HTTP {resp.status_code}")
    return resp


def isolate_voice(audio: np.ndarray, sr: int, api_key: str) -> np.ndarray:
    """Remove background noise with the audio isolation endpoint."""
    files = {"audio": ("track.wav", encode_wav(audio, sr), "audio/wav")}
    resp = _post("audio-isolation", api_key, files=files)
    try:
        return decode_audio_bytes(resp.content, sr)
    except Exception as e:
        raise ElevenLabsError("the returned audio could not be decoded") from e


def transcribe(audio: np.ndarray, sr: int, api_key: str) -> dict:
    """
    Transcribe English speech with Scribe v2.

    Returns {"text": str, "words": [{"text", "start", "end"}]}, times in seconds.
    """
    resp = _post(
        "speech-to-text",
        api_key,
        data={
            "model_id": "scribe_v2",
            "language_code": "en",
            "timestamps_granularity": "word",
        },
        files={"file": ("track.wav", encode_wav(audio, sr), "audio/wav")},
    )
    try:
        result = resp.json()
        words = [
            {
                "text": w["text"].strip(),
                "start": round(w.get("start") or 0.0, 3),
                "end": round(w.get("end") or 0.0, 3),
            }
            for w in result.get("words") or []
            # The list also holds the spaces between words and audio events.
            if w.get("type") == "word" and (w.get("text") or "").strip()
        ]
        return {"text": (result.get("text") or "").strip(), "words": words}
    except (ValueError, AttributeError, TypeError) as e:
        raise ElevenLabsError("the response could not be read") from e


def enhance_main_voices(tracks: list, sr: int, api_key: str) -> list:
    """
    Isolate and transcribe the main voices, in place. Returns a list of warnings.

    Sets "enhanced" (isolation was applied) and "transcription" on every track,
    so the output has the same shape whether or not there is a key.
    """
    warnings = []
    for track in tracks:
        track["enhanced"] = False
        track["transcription"] = {"text": "", "words": []}
        if not api_key or not track["is_main"]:
            continue

        try:
            track["audio_np"] = isolate_voice(track["audio_np"], sr, api_key)
            track["enhanced"] = True
        except ElevenLabsError as e:
            warnings.append(f"speaker {track['speaker']}: voice isolation failed ({e})")

        try:
            track["transcription"] = transcribe(track["audio_np"], sr, api_key)
        except ElevenLabsError as e:
            warnings.append(f"speaker {track['speaker']}: transcription failed ({e})")
    return warnings
