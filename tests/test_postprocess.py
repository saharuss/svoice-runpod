import math

import numpy as np
import pytest

from svoice_service.postprocess import (
    IDENTITY_MATCH_THRESHOLD,
    MAIN_VOICE_THRESHOLD,
    PEAK_LIMIT_DB,
    TARGET_LOUDNESS_DB,
    combine_confidence,
    is_main_voice,
    l2_normalize,
    match_identities,
    match_speaker,
    normalize_audio,
    rank_tracks,
    rejected_by_vad,
    rms,
)


def sine(amplitude, seconds=1.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return (amplitude * np.sin(2 * math.pi * 220 * t)).astype(np.float32)


def db(value):
    return 20 * math.log10(value)


# ── Loudness ─────────────────────────────────────────────────

@pytest.mark.parametrize("amplitude", [0.001, 0.05, 0.9])
def test_normalize_brings_quiet_and_loud_audio_to_the_same_level(amplitude):
    assert db(rms(normalize_audio(sine(amplitude)))) == pytest.approx(TARGET_LOUDNESS_DB, abs=0.01)


def test_normalize_limits_the_peak_and_keeps_the_shape():
    # One loud click in a quiet signal: reaching the target level would clip it.
    audio = sine(0.001)
    audio[100] = 1.0
    out = normalize_audio(audio)
    assert db(np.max(np.abs(out))) == pytest.approx(PEAK_LIMIT_DB, abs=0.01)
    np.testing.assert_allclose(out / out[100], audio / audio[100], rtol=1e-4, atol=1e-7)


def test_normalize_leaves_silence_alone():
    audio = np.zeros(1600, dtype=np.float32)
    assert np.array_equal(normalize_audio(audio), audio)
    assert len(normalize_audio(np.zeros(0, dtype=np.float32))) == 0


def test_normalize_keeps_float32():
    assert normalize_audio(sine(0.9)).dtype == np.float32


# ── Confidence ───────────────────────────────────────────────

def test_confidence_weights_add_up():
    assert combine_confidence(1.0, 0.0, 0.0) == 1.0
    assert combine_confidence(1.0, -2.0, 1.0) == 0.30
    assert combine_confidence(1.0, -0.2, 1.0) == 0.80
    assert combine_confidence(1.0, -2.0, 0.0) == 0.50
    assert combine_confidence(1.0, -1.1, 1.0) == 0.55  # halfway up the clarity scale


def test_confidence_stays_between_zero_and_one():
    assert combine_confidence(1.0, 5.0, 0.0) == 1.0
    assert combine_confidence(0.05, -9.0, 1.0) == 0.015


def test_a_track_without_speech_is_rejected_whatever_whisper_says():
    assert rejected_by_vad(0.049)
    assert not rejected_by_vad(0.05)
    assert combine_confidence(0.049, 0.0, 0.0) == 0.015
    assert not is_main_voice(combine_confidence(0.049, 0.0, 0.0))


def test_main_voice_threshold_is_inclusive():
    assert is_main_voice(MAIN_VOICE_THRESHOLD)
    assert not is_main_voice(MAIN_VOICE_THRESHOLD - 0.001)


# ── Order ────────────────────────────────────────────────────

def test_speaker_numbers_follow_the_sorted_order():
    tracks = [{"confidence": c, "source": s} for s, c in enumerate([0.1, 0.9, 0.3, 0.29])]
    ranked = rank_tracks(tracks)
    assert [t["source"] for t in ranked] == [1, 2, 3, 0]
    assert [t["speaker"] for t in ranked] == [1, 2, 3, 4]
    assert [t["is_main"] for t in ranked] == [True, True, False, False]


def test_equal_confidence_keeps_the_model_order():
    ranked = rank_tracks([{"confidence": 0.5, "source": s} for s in range(3)])
    assert [t["source"] for t in ranked] == [0, 1, 2]


# ── Identity matching ────────────────────────────────────────

def at_similarity(similarity):
    """A unit vector whose cosine similarity with [1, 0] is the given value."""
    return np.array([similarity, math.sqrt(1 - similarity ** 2)])


TARGET = np.array([1.0, 0.0])


def test_match_speaker_picks_the_closest_and_skips_missing_embeddings():
    index, similarity = match_speaker(TARGET, [at_similarity(0.4), None, at_similarity(0.8)])
    assert index == 2
    assert similarity == pytest.approx(0.8)


def test_match_speaker_without_a_usable_candidate():
    assert match_speaker(TARGET, []) == (None, 0.0)
    assert match_speaker(TARGET, [None]) == (None, 0.0)
    assert match_speaker(TARGET, [at_similarity(-0.5)]) == (None, 0.0)
    assert match_speaker(None, [TARGET]) == (None, 0.0)


def test_identity_threshold_is_inclusive():
    at = match_identities([TARGET], ["Ada"], [at_similarity(IDENTITY_MATCH_THRESHOLD)])
    assert at == {"0": {"name": "Ada", "similarity": 0.25}}
    # 0.24996 rounds to 0.25 for display, but it is still below the threshold.
    assert match_identities([TARGET], ["Ada"], [at_similarity(0.24996)]) == {}


def test_matches_are_keyed_by_track_position():
    tracks = [np.array([0.0, 1.0]), None, TARGET]
    matches = match_identities(tracks, ["Ada", "Grace"], [at_similarity(0.9), at_similarity(0.1)])
    assert {key: match["name"] for key, match in matches.items()} == {"0": "Grace", "2": "Ada"}


def test_l2_normalize():
    np.testing.assert_allclose(l2_normalize(np.array([3.0, 4.0])), [0.6, 0.8])
    np.testing.assert_array_equal(l2_normalize(np.zeros(2)), [0.0, 0.0])
