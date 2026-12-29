#!/usr/bin/env python3
"""
Makes the files that the recorded demo plays, by running the real model once.

    python scripts/make_recorded_demo.py /path/to/checkpoint.th

For every file in svoice-web/public/samples it writes the mixture and each
output track to svoice-web/public/demo/<id>/, plus manifest.json. The format of
the manifest is described in svoice-web/README.md.

Needs torch and numpy, and ffmpeg on the PATH. A GPU is not
needed. The checkpoint is read with svoice_service/safe_checkpoint.py, so a file
from an unknown source cannot run code here.

The tracks are the model's own output with the worker's loudness normalisation.
Silero VAD, Whisper and ElevenLabs are not part of it, so is_main follows the
energy rule below instead of the worker's confidence score. Every track is
written, whatever it sounds like.
"""

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from svoice_service.postprocess import normalize_audio, rms  # noqa: E402
from svoice_service.safe_checkpoint import load_model  # noqa: E402

PUBLIC = REPO / "svoice-web" / "public"

# File in public/samples, and how many people speak in it (from its name). Where each file
# comes from is in svoice-web/README.md.
SAMPLES = [("2people.wav", 2), ("4people.wav", 4), ("5people.wav", 5), ("7people.wav", 7)]

FRAME_SECONDS = 0.02
# Both rules compare a track with the loudest track of the same sample, because
# the model does not keep the absolute level of its input. Set by hand.
ACTIVE_WITHIN_DB = 30   # a frame is active down to this far below the loudest track's level
MAIN_WITHIN_DB = 10     # a track is a main voice down to this far below the loudest track
FLOOR_DB = -120.0       # written for digital silence


def decibels(level: float) -> float:
    return max(FLOOR_DB, 20 * np.log10(level)) if level > 0 else FLOOR_DB


def decode(path: Path, sample_rate: int) -> np.ndarray:
    """Any audio file as mono float32 samples."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path,
         "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def write_m4a(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "-",
         "-c:a", "aac", "-b:a", "64k", "-map_metadata", "-1", "-fflags", "+bitexact",
         "-flags:a", "+bitexact", "-movflags", "+faststart", path],
        check=True, input=np.clip(audio, -1, 1).astype(np.float32).tobytes(),
    )


def active_ratio(audio: np.ndarray, sample_rate: int, threshold_db: float) -> float:
    """Share of 20 ms frames whose level reaches the threshold."""
    size = int(FRAME_SECONDS * sample_rate)
    frames = audio[: len(audio) // size * size].reshape(-1, size)
    levels = np.sqrt(np.mean(frames ** 2, axis=1))
    return float(np.mean(levels >= 10 ** (threshold_db / 20)))


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two signals without regard to sign: 1.0 is the same signal."""
    size = np.linalg.norm(a) * np.linalg.norm(b)
    return float(abs(np.dot(a, b)) / size) if size > 0 else 0.0


def separate(model, mixture: np.ndarray) -> np.ndarray:
    """[T] samples to [C, T] tracks, the same way handler.py does it."""
    with torch.no_grad():
        return model(torch.from_numpy(mixture).unsqueeze(0))[-1][0].numpy()


def make_sample(model, name: str, speakers: int, out: Path) -> dict:
    sample_id = Path(name).stem
    folder = out / sample_id
    folder.mkdir(parents=True, exist_ok=True)

    mixture = decode(PUBLIC / "samples" / name, model.sr)
    started = time.time()
    estimates = separate(model, mixture)
    took = time.time() - started
    if not np.isfinite(estimates).all():
        raise SystemExit(f"{name}: the model returned values that are not numbers")

    levels = [decibels(rms(track)) for track in estimates]
    loudest = max(levels)
    print(f"\n{name}: {speakers} speakers, {len(mixture) / model.sr:.1f} s, "
          f"mixture {decibels(rms(mixture)):.1f} dB, {len(estimates)} tracks in {took:.1f} s")
    print("  track   level  active  main  peak after norm.  like mixture  most like track")

    write_m4a(folder / "mixture.m4a", mixture, model.sr)
    tracks = []
    for number, (estimate, level) in enumerate(zip(estimates, levels, strict=True), start=1):
        normalised = normalize_audio(estimate)
        write_m4a(folder / f"track-{number}.m4a", normalised, model.sr)
        track = {
            "index": number,
            "file": f"demo/{sample_id}/track-{number}.m4a",
            "rms_db": round(level, 1),
            "active_ratio": round(
                active_ratio(estimate, model.sr, loudest - ACTIVE_WITHIN_DB), 3),
            "is_main": bool(level > FLOOR_DB and level >= loudest - MAIN_WITHIN_DB),
        }
        tracks.append(track)

        like, other = max((similarity(estimate, e), i)
                          for i, e in enumerate(estimates, start=1) if i != number)
        print(f"  {number:5d}  {level:6.1f}  {track['active_ratio']:6.2f}  "
              f"{'yes' if track['is_main'] else 'no':>4}  {np.abs(normalised).max():16.2f}  "
              f"{similarity(estimate, mixture):12.2f}  {like:.2f} (track {other})")
    print(f"  main voices by the energy rule: {sum(t['is_main'] for t in tracks)}")

    return {
        "id": sample_id,
        "title": f"{speakers} Speakers",
        "mixture": f"demo/{sample_id}/mixture.m4a",
        "seconds": round(len(mixture) / model.sr, 2),
        "speakers_in_mixture": speakers,
        "tracks": tracks,
    }


def describe(samples: list) -> str:
    """The note under the demo: how is_main was decided, and where it is off."""
    note = (
        "The checkpoint is the one published with github.com/muhammad-ahmed-ghani/svoice_demo, "
        "trained on LibriMix mixtures of 7 speakers; it is not included. The recording with 2 "
        "speakers is from the debug set of facebookresearch/svoice (LibriSpeech voices), those "
        "with 4 and 5 are mixed from LibriSpeech test-clean (CC BY 4.0) by "
        "scripts/make_sample_mixtures.py, the one with 7 is from svoice_demo. "
        "Main Voices follows an energy rule "
        f"here: a track at most {MAIN_WITHIN_DB} dB quieter than the loudest track of its "
        "recording. It is not the worker's score from Silero VAD and Whisper. Active means "
        f"20 ms frames at most {ACTIVE_WITHIN_DB} dB below the level of the loudest track, "
        "which includes noise and leaked voices. "
        "The model always returns seven tracks, so a recording with fewer speakers also "
        "gives leftover tracks. All tracks are brought to the same loudness, so a leftover "
        "track sounds louder here than the model made it."
    )
    for sample in samples:
        marked = sum(track["is_main"] for track in sample["tracks"])
        speakers = sample["speakers_in_mixture"]
        if marked != speakers:
            note += f" In the recording with {speakers} speakers the rule marks {marked} tracks."
    return note


def main():
    parser = argparse.ArgumentParser(description="Make the files of the recorded demo.")
    parser.add_argument("checkpoint", type=Path, help="svoice checkpoint written by train.py")
    parser.add_argument("--out", type=Path, default=PUBLIC / "demo",
                        help="output folder (default: svoice-web/public/demo)")
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    parameters = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"SWave: N={model.N} L={model.L} H={model.H} R={model.R}, {model.C} tracks, "
          f"{model.sr} Hz, {parameters:.2f} M parameters")

    samples = [make_sample(model, name, speakers, args.out) for name, speakers in SAMPLES]
    manifest = {
        "model": {
            "name": "SWave",
            "speakers": model.C,
            "sample_rate": model.sr,
            "parameters_millions": round(parameters, 2),
            "note": describe(samples),
        },
        "generated": datetime.date.today().isoformat(),
        "samples": samples,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nWrote {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
