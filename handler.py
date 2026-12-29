"""
RunPod serverless worker: separates a recording of several speakers into one track per speaker.

Steps:
  1. The svoice model (SWave) splits the mixture into a fixed number of tracks.
  2. Each track is normalised to the same loudness.
  3. Silero VAD and Whisper tiny score each track; from 0.3 up it is a main voice.
  4. Optional, with ELEVENLABS_API_KEY: main voices are sent to ElevenLabs for
     voice isolation and transcription (English).
  5. Optional, with "identities": ECAPA-TDNN embeddings match tracks to known voices.

Input:
    {
        "input": {
            "audio_base64": "<base64 of an audio file>",     # this one, or audio_url
            "audio_url": "https://example.com/mix.wav",
            "sample_rate": 16000,                            # optional, see below
            "identities": [                                  # optional
                {"name": "Ada", "audio_base64": "<base64 of a recording of Ada>"}
            ]
        }
    }

  Audio can be WAV, FLAC, OGG, MP3, M4A or AAC. It is mixed down to mono and
  resampled to sample_rate, which is also the rate of the returned tracks. Use
  the rate the checkpoint was trained at (16000 for the one I ran).

Output:
    {
        "separated_tracks": [                 # most confident track first
            {
                "speaker": 1,                 # position in this list, from 1
                "confidence": 0.92,           # 0 to 1, a hand-weighted score, not a probability
                "is_main": true,              # confidence >= 0.3; needs no ElevenLabs key
                "enhanced": true,             # ElevenLabs voice isolation was applied
                "audio_base64": "<base64 of a 16-bit WAV>",
                "transcription": {            # empty text and list if not transcribed
                    "text": "Hello, how are you?",
                    "words": [{"text": "Hello,", "start": 0.12, "end": 0.44}]
                }
            }
        ],
        "num_speakers": 7,                    # tracks the model produces, not people it found
        "main_voices": 2,
        "elevenlabs_enabled": true,           # false: no key, step 4 was skipped
        "warnings": [],                       # optional steps that failed, one line each
        "identity_matches": {                 # only when a track matched an identity
            "0": {"name": "Ada", "similarity": 0.61}    # key: index in separated_tracks, from 0
        }
    }

  A job that cannot run returns {"error": "<reason>"} instead.
"""

import logging
import os
import sys

import numpy as np
import requests
import runpod
import torch
import whisper

from svoice.utils import deserialize_model
from svoice_service import elevenlabs, pretrained, safe_checkpoint
from svoice_service.audio import decode_audio, decode_audio_bytes, encode_audio, resample
from svoice_service.postprocess import (
    combine_confidence,
    l2_normalize,
    match_identities,
    normalize_audio,
    rank_tracks,
    rejected_by_vad,
    rms,
)

logger = logging.getLogger("svoice-handler")
logging.basicConfig(level=logging.INFO, stream=sys.stderr)

MODEL_PATH = os.environ.get("MODEL_PATH", "/app/model/checkpoint.th")
ALLOW_UNSAFE_CHECKPOINT = os.environ.get("ALLOW_UNSAFE_CHECKPOINT", "") == "1"
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_SAMPLE_RATE = 16000
# Silero VAD, Whisper and ECAPA-TDNN all expect 16 kHz.
SCORING_SAMPLE_RATE = 16000
VAD_WINDOW = 512            # samples per call, fixed by Silero VAD at 16 kHz
VAD_SPEECH_PROBABILITY = 0.5

# What a failed or missing scorer contributes while the other one works: a middle
# value, plus a warning. Without any scorer a track gets 0, see score_voice_confidence.
NEUTRAL_VAD_RATIO = 0.5
NEUTRAL_WHISPER = (-1.0, 0.5)   # average log-probability, no-speech probability


# ─────────────────────────────────────────────────────────────
#  MODEL LOADING  (runs once on cold start)
# ─────────────────────────────────────────────────────────────
model = None
model_error = "the model has not been loaded"
whisper_model = None
vad_model = None
ecapa_model = None


def read_checkpoint(path: str):
    """
    Build the separation model from a checkpoint file.

    A checkpoint written by train.py is read with the restricted loader in
    svoice_service/safe_checkpoint.py, which runs no code from the file. That is
    the default, because checkpoints for this model are passed around as pickles.

    Three simpler layouts (args plus best_state, a bare serialized model, a
    pickled module) need ordinary unpickling, which does run code from the file.
    They load only with ALLOW_UNSAFE_CHECKPOINT=1: set it for a file you made
    yourself, never for a download.
    """
    if not ALLOW_UNSAFE_CHECKPOINT:
        return safe_checkpoint.load_model(path)

    pkg = torch.load(path, map_location=DEVICE, weights_only=False)

    if "model" in pkg and isinstance(pkg["model"], dict) and "class" in pkg["model"]:
        net = deserialize_model(pkg["model"])
        if pkg.get("best_state") is not None:
            net.load_state_dict(pkg["best_state"])
            logger.info("Loaded best_state from checkpoint")
        return net

    if "best_state" in pkg and "args" in pkg:
        from svoice.models.swave import SWave
        args = pkg["args"]
        net = SWave(**{**args.swave, "sr": args.sample_rate, "segment": args.segment})
        net.load_state_dict(pkg["best_state"])
        logger.info("Rebuilt model from args and best_state")
        return net

    if "model" in pkg and not isinstance(pkg["model"], dict):
        return pkg["model"]
    return deserialize_model(pkg.get("model", pkg))


def load_model():
    """Load the svoice checkpoint. On failure the worker starts anyway and every job says why."""
    global model, model_error
    if not os.path.isfile(MODEL_PATH):
        model_error = (
            f"no checkpoint at {MODEL_PATH}. The image does not include one: "
            "mount or copy a svoice checkpoint there, or set MODEL_PATH"
        )
        logger.error("Model not loaded: %s", model_error)
        return
    try:
        logger.info("Loading model from %s", MODEL_PATH)
        net = read_checkpoint(MODEL_PATH)
        net.eval()
        net.to(DEVICE)
    except Exception as e:
        model_error = f"the checkpoint at {MODEL_PATH} could not be read ({type(e).__name__}: {e})"
        logger.exception("Model not loaded")
        return
    model, model_error = net, None
    logger.info("Model loaded on %s (%s parameters)",
                DEVICE, f"{sum(p.numel() for p in model.parameters()):,}")


def load_optional(name: str, loader, *args):
    """Load a model that jobs can do without. Returns None on failure."""
    try:
        loaded = loader(*args)
        logger.info("%s loaded", name)
        return loaded
    except Exception:
        logger.exception("%s could not be loaded", name)
        return None


def load_all():
    global whisper_model, vad_model, ecapa_model
    load_model()
    whisper_model = load_optional("Whisper tiny", pretrained.load_whisper, DEVICE.type)
    vad_model = load_optional("Silero VAD", pretrained.load_vad)
    ecapa_model = load_optional("ECAPA-TDNN", pretrained.load_ecapa, DEVICE.type)


# ─────────────────────────────────────────────────────────────
#  INFERENCE
# ─────────────────────────────────────────────────────────────
def download_audio(url: str, target_sr: int) -> np.ndarray:
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    return decode_audio_bytes(resp.content, target_sr)


def run_inference(net, audio: np.ndarray) -> np.ndarray:
    """Separate [T] mono samples into [C, T] tracks, in one pass over the whole signal."""
    mixture = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        # One estimate, from the last block. In training mode there is one per block.
        result = net(mixture)[-1]  # [1, C, T]
    return result[0].cpu().numpy()


# ─────────────────────────────────────────────────────────────
#  VOICE CONFIDENCE  (Silero VAD + Whisper)
# ─────────────────────────────────────────────────────────────
def vad_speech_ratio(audio_16k: np.ndarray) -> float:
    """Share of the track that Silero VAD calls speech, from 0 to 1."""
    # The VAD is recurrent: without a reset, the end of one track would
    # influence the start of the next.
    vad_model.reset_states()
    samples = torch.tensor(audio_16k, dtype=torch.float32)
    with torch.no_grad():
        probabilities = [
            vad_model(samples[i:i + VAD_WINDOW], SCORING_SAMPLE_RATE).item()
            for i in range(0, len(samples) - VAD_WINDOW, VAD_WINDOW)
        ]
    if not probabilities:
        return 0.0
    return sum(p > VAD_SPEECH_PROBABILITY for p in probabilities) / len(probabilities)


def whisper_measures(audio_16k: np.ndarray):
    """Whisper's (average log-probability, no-speech probability) over all segments."""
    result = whisper.transcribe(
        whisper_model, audio_16k, language="en", fp16=(DEVICE.type == "cuda"), verbose=None,
    )
    segments = result["segments"]
    if not segments:
        return -2.0, 1.0
    count = len(segments)
    return (
        sum(s["avg_logprob"] for s in segments) / count,
        sum(s["no_speech_prob"] for s in segments) / count,
    )


def score_voice_confidence(audio: np.ndarray, sr: int):
    """
    Score one track. Returns (confidence, list of what went wrong).

    The confidence is 0 when neither VAD nor Whisper could judge the track. Two neutral
    values would make every track a main voice, and main voices are sent to ElevenLabs.
    """
    problems = []
    if rms(audio) < 1e-7:
        return 0.0, problems

    audio_16k = resample(audio, sr, SCORING_SAMPLE_RATE)

    scored = False

    vad_ratio = NEUTRAL_VAD_RATIO
    if vad_model is not None:
        try:
            vad_ratio = vad_speech_ratio(audio_16k)
            scored = True
        except Exception as e:
            logger.exception("VAD scoring failed")
            problems.append(f"voice activity scoring failed ({type(e).__name__})")

    avg_logprob, no_speech_prob = NEUTRAL_WHISPER
    if whisper_model is not None and not rejected_by_vad(vad_ratio):
        try:
            avg_logprob, no_speech_prob = whisper_measures(audio_16k)
            scored = True
        except Exception as e:
            logger.exception("Whisper scoring failed")
            problems.append(f"Whisper scoring failed ({type(e).__name__})")

    if not scored:
        problems.append("not scored, so not a main voice")
        return 0.0, problems

    confidence = combine_confidence(vad_ratio, avg_logprob, no_speech_prob)
    logger.info("Voice confidence %.3f (vad=%.2f, logprob=%.2f, no_speech=%.2f)",
                confidence, vad_ratio, avg_logprob, no_speech_prob)
    return confidence, problems


# ─────────────────────────────────────────────────────────────
#  SPEAKER MATCHING  (ECAPA-TDNN)
# ─────────────────────────────────────────────────────────────
def extract_speaker_embedding(audio: np.ndarray, sr: int) -> np.ndarray:
    """L2-normalised 192-number embedding of the voice in a recording."""
    audio_16k = resample(audio, sr, SCORING_SAMPLE_RATE)
    waveform = torch.tensor(audio_16k, dtype=torch.float32).unsqueeze(0)
    return l2_normalize(ecapa_model.encode_batch(waveform).squeeze().cpu().numpy())


def find_identities(tracks: list, identities: list, sample_rate: int):
    """Match tracks to the given voices. Returns (matches, warnings)."""
    if ecapa_model is None:
        return {}, ["identity matching skipped: the speaker embedding model is not loaded"]

    warnings = []
    names, identity_embs = [], []
    # Identities are named by position in warnings and logs: a name is personal data.
    for number, identity in enumerate(identities, start=1):
        try:
            name = identity["name"]
            audio = decode_audio(identity["audio_base64"], sample_rate)
            identity_embs.append(extract_speaker_embedding(audio, sample_rate))
            names.append(name)
        except Exception as e:
            logger.exception("Identity %d could not be used", number)
            warnings.append(f"identity {number}: could not be used ({type(e).__name__})")

    track_embs = []
    for track in tracks:
        try:
            track_embs.append(extract_speaker_embedding(track["audio_np"], sample_rate))
        except Exception as e:
            logger.exception("No embedding for speaker %d", track["speaker"])
            track_embs.append(None)
            warnings.append(f"speaker {track['speaker']}: not compared with the "
                            f"identities ({type(e).__name__})")

    return match_identities(track_embs, names, identity_embs), warnings


# ─────────────────────────────────────────────────────────────
#  MAIN HANDLER
# ─────────────────────────────────────────────────────────────
def handler(job):
    """Run one job. See the top of this file for the input and output."""
    job_input = job.get("input") or {}
    audio_b64 = job_input.get("audio_base64")
    audio_url = job_input.get("audio_url")
    identities = job_input.get("identities") or []

    if not audio_b64 and not audio_url:
        return {"error": "Provide either 'audio_base64' or 'audio_url' in input."}
    if not isinstance(identities, list):
        return {"error": "'identities' must be a list of {name, audio_base64}."}
    try:
        sample_rate = int(job_input.get("sample_rate") or DEFAULT_SAMPLE_RATE)
    except (TypeError, ValueError):
        sample_rate = 0
    if sample_rate <= 0:
        return {"error": "'sample_rate' must be a positive whole number."}
    if model is None:
        return {"error": f"Model not loaded: {model_error}."}

    try:
        if audio_b64:
            audio = decode_audio(audio_b64, sample_rate)
        else:
            audio = download_audio(audio_url, sample_rate)
    except Exception as e:
        return {"error": f"Failed to load audio: {e}"}
    logger.info("Audio loaded: %.2f s at %d Hz", len(audio) / sample_rate, sample_rate)

    try:
        estimates = run_inference(model, audio)  # [C, T]
    except Exception as e:
        logger.exception("Inference failed")
        return {"error": f"Inference failed: {e}"}

    # ── Normalise, score and order the tracks ────────────────
    warnings = []
    if vad_model is None:
        warnings.append("Silero VAD is not loaded: confidence is computed without it")
    if whisper_model is None:
        warnings.append("Whisper is not loaded: confidence is computed without it")

    tracks = []
    for estimate in estimates:
        track_audio = normalize_audio(estimate)
        confidence, problems = score_voice_confidence(track_audio, sample_rate)
        tracks.append({"confidence": confidence, "audio_np": track_audio, "problems": problems})
    tracks = rank_tracks(tracks)
    for track in tracks:
        warnings += [f"speaker {track['speaker']}: {p}" for p in track["problems"]]

    # ── Optional steps ───────────────────────────────────────
    warnings += elevenlabs.enhance_main_voices(tracks, sample_rate, ELEVENLABS_API_KEY)

    identity_matches = {}
    if identities:
        identity_matches, problems = find_identities(tracks, identities, sample_rate)
        warnings += problems

    # ── Build the response ───────────────────────────────────
    for warning in warnings:
        logger.warning("%s", warning)
    main_voices = sum(track["is_main"] for track in tracks)
    logger.info("Separated %d tracks, %d main voices, ElevenLabs %s",
                len(tracks), main_voices, "on" if ELEVENLABS_API_KEY else "off")

    result = {
        "separated_tracks": [
            {
                "speaker": track["speaker"],
                "confidence": track["confidence"],
                "is_main": track["is_main"],
                "enhanced": track["enhanced"],
                "audio_base64": encode_audio(track["audio_np"], sample_rate),
                "transcription": track["transcription"],
            }
            for track in tracks
        ],
        "num_speakers": len(tracks),
        "main_voices": main_voices,
        "elevenlabs_enabled": bool(ELEVENLABS_API_KEY),
        "warnings": warnings,
    }
    if identity_matches:
        result["identity_matches"] = identity_matches
    return result


if __name__ == "__main__":
    load_all()
    runpod.serverless.start({"handler": handler})
