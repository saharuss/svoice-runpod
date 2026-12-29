# ============================================================
# svoice – RunPod Serverless Docker Image
# CUDA 11.8 · Python 3.10 · PyTorch 2.0
#
# The image holds the code and the three small pretrained models that score and
# match voices. It does not hold a svoice checkpoint: without one the worker
# starts, and every job answers "Model not loaded: no checkpoint at ...".
#
# Environment variables, set when the container runs:
#
#   MODEL_PATH           Where the svoice checkpoint is.
#                        Default: /app/model/checkpoint.th
#                        Mount a folder with the file there, or point this at a
#                        volume, on RunPod for example
#                        /runpod-volume/checkpoint.th. A checkpoint written
#                        by train.py is read with a restricted loader that runs
#                        no code from the file.
#
#   ALLOW_UNSAFE_CHECKPOINT
#                        Optional. Set to 1 to load other checkpoint layouts (a
#                        pickled module, for example) with ordinary unpickling,
#                        which runs code from the file. Only for a file you made
#                        yourself.
#
#   ELEVENLABS_API_KEY   Optional, no default. With a key, the main voices are
#                        sent to ElevenLabs for voice isolation and
#                        transcription. Without one, both steps are skipped.
#
#   RUNPOD_DEBUG_LEVEL   Default here: INFO. The RunPod SDK's own default is
#                        DEBUG, which writes every result to the log, including
#                        transcribed text and audio.
#
#   docker build -t svoice-runpod .
#   docker run --rm --gpus all -v "$PWD/model:/app/model" svoice-runpod \
#     python handler.py --test_input '{"input": {"audio_url": "https://..."}}'
# ============================================================
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/app/model/checkpoint.th \
    RUNPOD_DEBUG_LEVEL=INFO

# ── System packages ──────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv python3-pip \
    libsndfile1 ffmpeg wget curl && \
    ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/python3.10 /usr/bin/python3 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# ── Pip upgrade ──────────────────────────────────────────────
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

# ── PyTorch + torchaudio (CUDA 11.8) ────────────────────────
RUN pip install --no-cache-dir \
    torch==2.0.1 \
    torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118

# ── Python dependencies ─────────────────────────────────────
RUN pip install --no-cache-dir \
    numpy==1.24.4 \
    librosa==0.10.1 \
    soundfile==0.12.1 \
    tqdm==4.66.1 \
    hydra-core==1.3.2 \
    omegaconf==2.3.0 \
    runpod==1.6.2 \
    requests==2.31.0 \
    pydub==0.25.1 \
    speechbrain==1.0.0 \
    "huggingface_hub<0.24"

# ── Whisper (its setup.py needs pkg_resources, which newer setuptools no longer has) ──
RUN pip install --no-cache-dir "setuptools<71" && \
    pip install --no-cache-dir --no-build-isolation openai-whisper==20231117

# ── Pretrained models: Silero VAD, Whisper tiny, ECAPA-TDNN ──
# Versions are pinned in pretrained.py. It is copied on its own so that other
# code changes do not download the models again.
WORKDIR /app
COPY svoice_service/pretrained.py /app/svoice_service/pretrained.py
RUN python -m svoice_service.pretrained

# The models are on disk now: do not ask Hugging Face about them on a cold start.
ENV HF_HUB_OFFLINE=1

# ── Application code ─────────────────────────────────────────
COPY svoice/ /app/svoice/
COPY svoice_service/ /app/svoice_service/
COPY handler.py /app/handler.py

# ── Entrypoint ───────────────────────────────────────────────
CMD ["python", "/app/handler.py"]
