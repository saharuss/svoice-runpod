import base64
import io

import numpy as np
import pytest
import soundfile as sf

from svoice_service.audio import decode_audio, encode_audio, encode_wav


def wav_base64(samples, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


def test_decode_mono_wav():
    samples = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    out = decode_audio(wav_base64(samples), 16000)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, samples, atol=1 / 32768)


def test_decode_mixes_stereo_down_to_mono():
    left, right = np.full(800, 0.4), np.full(800, 0.2)
    out = decode_audio(wav_base64(np.stack([left, right], axis=1)), 16000)
    assert out.shape == (800,)
    np.testing.assert_allclose(out, 0.3, atol=1e-4)


def test_decode_rejects_a_file_without_samples():
    with pytest.raises(ValueError, match="no audio samples"):
        decode_audio(wav_base64(np.zeros(0)), 16000)


def test_encode_then_decode():
    samples = np.sin(np.arange(1600) / 10).astype(np.float32) * 0.8
    np.testing.assert_allclose(decode_audio(encode_audio(samples, 16000), 16000),
                               samples, atol=1 / 32768)


def test_encode_clips_instead_of_wrapping_around():
    data, sr = sf.read(io.BytesIO(encode_wav(np.array([2.0, -2.0]), 8000)))
    assert sr == 8000
    np.testing.assert_allclose(data, [1.0, -1.0], atol=1e-3)
