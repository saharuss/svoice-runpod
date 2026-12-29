"""
The pretrained models that are downloaded, each pinned to a fixed version.

The Dockerfile calls these functions while building the image, so a cold start
finds the files on disk and needs no network.
"""

import os

# v6.2 was the newest release when this worker was deployed in February 2026.
SILERO_VAD_REPO = "snakers4/silero-vad:v6.2"

ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
ECAPA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "models", "ecapa")

# The whisper package checks a SHA-256 of the file it downloads, so the version
# of the package pins this one.
WHISPER_MODEL = "tiny"


def load_vad():
    """Silero VAD, on the CPU: finds the parts of a signal that are speech."""
    import torch
    # The tag is fixed, so torch.hub does not have to ask GitHub's API about it.
    model, _utils = torch.hub.load(
        SILERO_VAD_REPO, "silero_vad", trust_repo=True, skip_validation=True,
    )
    return model


def load_whisper(device: str):
    """Whisper tiny: used only to score how clear the speech is."""
    import whisper
    return whisper.load_model(WHISPER_MODEL, device=device)


def load_ecapa(device: str):
    """ECAPA-TDNN: turns a voice into a 192-number embedding for speaker matching."""
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(
        source=ECAPA_SOURCE,
        savedir=ECAPA_DIR,
        revision=ECAPA_REVISION,
        run_opts={"device": device},
    )


def download_all():
    load_vad()
    load_whisper("cpu")
    load_ecapa("cpu")


if __name__ == "__main__":
    download_all()
