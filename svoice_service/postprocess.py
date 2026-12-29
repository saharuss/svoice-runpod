"""
What happens to the separated tracks after the model has run.

Everything here is plain arithmetic on numpy arrays and numbers. It needs no
torch, no GPU and no network, so tests/ can cover it directly.
"""

import numpy as np

# Set by hand. None of these values is calibrated against labelled data, so a
# confidence of 0.8 does not mean "80 % likely".
MAIN_VOICE_THRESHOLD = 0.3       # confidence from which a track counts as a main voice
IDENTITY_MATCH_THRESHOLD = 0.25  # cosine similarity from which a name is given to a track
VAD_WEIGHT = 0.30                # share of 32 ms windows that Silero VAD calls speech
CLARITY_WEIGHT = 0.50            # Whisper's average log-probability, mapped to 0..1
SPEECH_WEIGHT = 0.20             # 1 - Whisper's no-speech probability
VAD_REJECT_RATIO = 0.05          # below this share of speech, Whisper is not run at all

SILENCE_THRESHOLD = 1e-6         # RMS below this: the track is silent, do not amplify it
TARGET_LOUDNESS_DB = -20.0       # target RMS level in dBFS (plain RMS, not LUFS)
PEAK_LIMIT_DB = -1.0             # no sample may be louder than this


def rms(audio: np.ndarray) -> float:
    """Root mean square level. 0.0 for an empty array."""
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio ** 2)))


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Bring the RMS level to TARGET_LOUDNESS_DB, then scale down if a peak is too high."""
    level = rms(audio)
    if level < SILENCE_THRESHOLD:
        return audio

    gain_db = TARGET_LOUDNESS_DB - 20 * np.log10(level)
    audio = audio * float(10 ** (gain_db / 20.0))

    peak = float(np.max(np.abs(audio)))
    ceiling = float(10 ** (PEAK_LIMIT_DB / 20.0))
    if peak > ceiling:
        audio = audio * (ceiling / peak)
    return audio


def rejected_by_vad(vad_ratio: float) -> bool:
    """True when a track holds so little speech that Whisper is not worth running."""
    return vad_ratio < VAD_REJECT_RATIO


def combine_confidence(vad_ratio: float, avg_logprob: float, no_speech_prob: float) -> float:
    """
    Combine the three voice measurements into one number from 0 to 1.

    A track that Silero VAD rejects gets a value close to zero whatever Whisper
    would say, because Whisper tends to invent words for noise.
    """
    if rejected_by_vad(vad_ratio):
        return round(vad_ratio * VAD_WEIGHT, 3)

    # An average log-probability of -2.0 or lower maps to 0, -0.2 or higher to 1.
    clarity = float(np.clip((avg_logprob + 2.0) / 1.8, 0.0, 1.0))
    speech = 1.0 - no_speech_prob
    confidence = VAD_WEIGHT * vad_ratio + CLARITY_WEIGHT * clarity + SPEECH_WEIGHT * speech
    return round(float(np.clip(confidence, 0.0, 1.0)), 3)


def is_main_voice(confidence: float) -> bool:
    return confidence >= MAIN_VOICE_THRESHOLD


def rank_tracks(tracks: list) -> list:
    """
    Order tracks from most to least confident and number them in that order.

    Each track is a dict with at least "confidence". Returns new dicts with
    "speaker" (1 for the most confident track) and "is_main" set.
    """
    ordered = sorted(tracks, key=lambda t: t["confidence"], reverse=True)
    return [
        {**track, "speaker": number, "is_main": is_main_voice(track["confidence"])}
        for number, track in enumerate(ordered, start=1)
    ]


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def match_speaker(target_emb, candidate_embs: list):
    """
    Find the candidate embedding closest to the target.

    All embeddings are L2-normalised, so the dot product is the cosine
    similarity. An embedding may be None when it could not be computed.
    Returns (index, similarity), or (None, 0.0) when no candidate has a
    similarity above zero.
    """
    best_index, best_similarity = None, 0.0
    if target_emb is None:
        return best_index, best_similarity
    for index, emb in enumerate(candidate_embs):
        if emb is None:
            continue
        similarity = float(np.dot(target_emb, emb))
        if similarity > best_similarity:
            best_index, best_similarity = index, similarity
    return best_index, best_similarity


def match_identities(track_embs: list, names: list, identity_embs: list) -> dict:
    """
    Give each track the name of the closest identity, if it is close enough.

    Tracks are matched one by one, so two tracks can get the same name.
    Returns {"<track position, from 0>": {"name", "similarity"}}, with an entry
    only for tracks that reached IDENTITY_MATCH_THRESHOLD.
    """
    matches = {}
    for position, track_emb in enumerate(track_embs):
        index, similarity = match_speaker(track_emb, identity_embs)
        if index is not None and similarity >= IDENTITY_MATCH_THRESHOLD:
            matches[str(position)] = {
                "name": names[index],
                "similarity": round(similarity, 4),
            }
    return matches
