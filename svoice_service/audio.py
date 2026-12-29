"""Decoding and encoding audio. Needs numpy and soundfile; librosa and pydub only when used."""

import base64
import io

import numpy as np
import soundfile as sf


def resample(audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
    if from_sr == to_sr:
        return audio
    import librosa  # slow to import, and not needed when the rate already matches
    return librosa.resample(audio, orig_sr=from_sr, target_sr=to_sr)


def decode_audio_bytes(audio_bytes: bytes, target_sr: int) -> np.ndarray:
    """
    Decode an audio file into mono float32 samples at the target sample rate.

    soundfile reads WAV, FLAC, OGG and MP3. Everything else (M4A, AAC) goes
    through pydub, which needs ffmpeg on the PATH.
    """
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except sf.LibsndfileError:
        from pydub import AudioSegment
        from pydub.exceptions import CouldntDecodeError
        try:
            segment = AudioSegment.from_file(io.BytesIO(audio_bytes))
        except CouldntDecodeError:
            # pydub's message is ffmpeg's whole log, which helps no caller.
            raise ValueError("not an audio file that ffmpeg can read") from None
        sr = segment.frame_rate
        data = np.array(segment.get_array_of_samples(), dtype=np.float32)
        data = data.reshape((-1, segment.channels)) / (2 ** (segment.sample_width * 8 - 1))

    if data.ndim > 1:
        data = data.mean(axis=1)
    if len(data) == 0:
        raise ValueError("the file holds no audio samples")
    return resample(data, sr, target_sr)


def decode_audio(audio_base64: str, target_sr: int) -> np.ndarray:
    return decode_audio_bytes(base64.b64decode(audio_base64), target_sr)


def encode_wav(audio: np.ndarray, sr: int) -> bytes:
    """Encode as 16-bit PCM WAV, which every browser can play."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def encode_audio(audio: np.ndarray, sr: int) -> str:
    return base64.b64encode(encode_wav(audio, sr)).decode("ascii")
