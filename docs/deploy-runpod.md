# Running the worker on RunPod

[`handler.py`](../handler.py) is a RunPod serverless worker around the [svoice](https://github.com/facebookresearch/svoice) speaker separation model. It takes one recording and returns one track per output of the model, with a confidence score and, optionally, a transcript and a name for each. [architecture.md](architecture.md) describes the steps. The commands below start from the root of the repo.

## What you need

- A svoice checkpoint. **None is included.** I ran a community 7-speaker checkpoint. The one behind the recorded demo is `checkpoint.th` from [svoice_demo](https://huggingface.co/spaces/ahmedghani/svoice_demo) (122,715,455 bytes, SHA-256 `9848cb16c9c0c98f687cf0d3edbc8ccdffd1503888b8327bbb05047eefa04c49`), whose repository is under CC BY-NC-SA 4.0. You can also train one with `train.py` (see [Meta's README](../README.upstream.md)).
- An NVIDIA GPU for reasonable speed. The worker falls back to the CPU.
- Optional: an ElevenLabs API key.

## Build

```bash
docker build -t svoice-runpod .
```

The image contains the code, Silero VAD, Whisper tiny and ECAPA-TDNN. It contains no svoice checkpoint. Without one the worker starts, and every job returns `{"error": "Model not loaded: no checkpoint at ..."}`.

## Try it locally

With no arguments, the worker runs the job in `test_input.json` once, prints the result and exits.

```bash
mkdir -p model && cp /path/to/checkpoint.th model/

python3 -c '
import base64, glob, json
audio = open(sorted(glob.glob("dataset/debug/mix/*.wav"))[0], "rb").read()
json.dump({"input": {"audio_base64": base64.b64encode(audio).decode()}}, open("test_input.json", "w"))'

docker run --rm --gpus all \
  -v "$PWD/model:/app/model" \
  -v "$PWD/test_input.json:/app/test_input.json" \
  svoice-runpod
```

## Deploy

1. Push the image to a registry.
2. Put the checkpoint on a RunPod network volume.
3. Create a serverless endpoint with the image and the volume, and set `MODEL_PATH=/runpod-volume/checkpoint.th`.

To put the checkpoint into an image instead, build a second one on top:

```dockerfile
FROM svoice-runpod
COPY checkpoint.th /app/model/checkpoint.th
```

## Cold start

When RunPod starts a new worker, it pulls the image if the machine does not have it, and the worker then loads four models before it takes a job: the checkpoint, Whisper tiny, Silero VAD and ECAPA-TDNN. All but the checkpoint are files in the image, so nothing is downloaded. I have not timed this version. The web app waits up to ten minutes for a result. An endpoint with at least one active worker avoids most of the wait and costs money while idle.

## Environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `MODEL_PATH` | `/app/model/checkpoint.th` | The svoice checkpoint. One written by `train.py` is read with a restricted loader that runs no code from the file. |
| `ALLOW_UNSAFE_CHECKPOINT` | unset | Set to `1` to load other layouts (a pickled module, for example) with ordinary unpickling, which runs code from the file. Only for a file you made yourself. |
| `ELEVENLABS_API_KEY` | none | Turns on voice isolation and transcription. The main voices are then sent to ElevenLabs. |
| `RUNPOD_DEBUG_LEVEL` | `INFO` in the image | At `DEBUG`, the RunPod SDK writes whole results to the log, transcripts included. |

## Request

`/run` queues a job and answers with its id:

```bash
curl -X POST "https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/run" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input": {"audio_url": "https://example.com/mixed_speakers.wav"}}'
```

Ask for the result with that id:

```bash
curl "https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/status/JOB_ID" \
  -H "Authorization: Bearer YOUR_API_KEY"
```

RunPod accepts [10 MB per `/run` request and keeps a result for 30 minutes](https://docs.runpod.io/serverless/endpoints/operation-reference). Base64 adds a third to the size of a file, so send longer recordings as `audio_url`.

The fields of `input`:

| Field | Meaning |
|-------|---------|
| `audio_base64` or `audio_url` | The recording: WAV, FLAC, OGG, MP3, M4A or AAC. |
| `sample_rate` | Optional, default 16000. Use the rate the checkpoint was trained at. |
| `identities` | Optional list of `{"name", "audio_base64"}`: recordings of known voices to match the tracks with. |

## Response

The `output` of a finished job:

```json
{
  "separated_tracks": [
    {
      "speaker": 1,
      "confidence": 0.92,
      "is_main": true,
      "enhanced": false,
      "audio_base64": "<base64 WAV>",
      "transcription": { "text": "", "words": [] }
    }
  ],
  "num_speakers": 7,
  "main_voices": 2,
  "elevenlabs_enabled": false,
  "warnings": [],
  "identity_matches": { "0": { "name": "Ada", "similarity": 0.61 } }
}
```

- Tracks are sorted by `confidence`, and `speaker` is the position in that order.
- `num_speakers` is the number of tracks the checkpoint produces, not the number of people in the recording. Tracks without a voice are meant to get a low confidence; I have not measured how often that works.
- `confidence` combines Silero VAD (30 %), Whisper's log-probability (50 %) and Whisper's no-speech probability (20 %). `is_main` means 0.3 or more. If neither Silero VAD nor Whisper could judge a track, its confidence is 0 and it is not a main voice. I set these numbers by hand; they are not calibrated. They do not depend on ElevenLabs.
- `enhanced` and `transcription` are filled in only with an ElevenLabs key, for main voices.
- The keys of `identity_matches` are positions in `separated_tracks`, counted from 0. A match needs a cosine similarity of 0.25, also set by hand. The field is left out when nothing matches.
- A job that cannot run returns `{"error": "..."}` instead.
- `warnings` lists optional steps that failed. The job still returns its tracks.
- Whisper and the transcription are set to English.
