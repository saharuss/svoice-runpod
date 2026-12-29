#!/usr/bin/env python3
"""
Build the 4- and 5-speaker sample recordings from LibriSpeech.

    python scripts/make_sample_mixtures.py /path/to/LibriSpeech

The folder must hold the test-clean part of LibriSpeech (https://www.openslr.org/12,
CC BY 4.0). The utterances are fixed below, so the two files can be rebuilt
exactly: each mixture takes the first seven seconds of one utterance per
speaker, brings every voice to the same level, adds them and scales the sum to
a peak of 0.89. Nothing is chosen by how well the model separates it.

Needs numpy and soundfile.
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
SECONDS = 7.0
VOICE_RMS = 0.05
PEAK = 0.89

# LibriSpeech test-clean, one utterance per speaker (speaker-chapter-utterance).
MIXTURES = {
    "4people.wav": [
        "121-121726-0000",
        "237-126133-0000",
        "61-70968-0010",
        "260-123286-0002",
    ],
    "5people.wav": [
        "1221-135766-0000",
        "1284-1180-0000",
        "1580-141083-0000",
        "672-122797-0002",
        "908-31957-0001",
    ],
}

OUT_DIR = Path(__file__).resolve().parent.parent / "svoice-web" / "public" / "samples"


def read_voice(root: Path, utterance: str) -> np.ndarray:
    speaker, chapter, _ = utterance.split("-")
    path = root / "test-clean" / speaker / chapter / f"{utterance}.flac"
    audio, rate = sf.read(path, dtype="float32")
    if rate != RATE:
        raise ValueError(f"{path} is at {rate} Hz, expected {RATE}")
    wanted = int(RATE * SECONDS)
    if len(audio) < wanted:
        raise ValueError(f"{path} is shorter than {SECONDS} s")
    voice = audio[:wanted]
    return voice * (VOICE_RMS / np.sqrt(np.mean(voice**2)))


def mix(root: Path, utterances: list[str]) -> np.ndarray:
    total = np.sum([read_voice(root, u) for u in utterances], axis=0)
    return total * (PEAK / np.max(np.abs(total)))


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip())
        return 2
    root = Path(sys.argv[1])
    for name, utterances in MIXTURES.items():
        audio = mix(root, utterances)
        sf.write(OUT_DIR / name, audio, RATE, subtype="PCM_16")
        print(f"{name}: {len(utterances)} voices, {len(audio) / RATE:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
