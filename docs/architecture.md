# Architecture

What happens to a recording, step by step, and where the code for it is.

## Live path

| # | Step | Where |
|---|---|---|
| 1 | The page checks the size and reads the recording, and the clips of known voices if there are any, as base64. | `svoice-web/app/page.live.tsx`: `processAudio` |
| 2 | The server route counts requests per address, checks size, file type and names, and sends the job to RunPod. The API key stays on the server. | `svoice-web/app/api/separate/route.live.ts`: `POST`; `svoice-web/lib/server/separation-request.ts`: `parseSeparationRequest` |
| 3 | The page asks for the job's state every two seconds, for up to ten minutes. | `svoice-web/lib/wait-for-job.ts`: `waitForJob`; `svoice-web/app/api/status/route.live.ts`: `GET` |
| 4 | RunPod hands the job to a worker. A new worker first loads the separation model, Whisper tiny, Silero VAD and ECAPA-TDNN. | `handler.py`: `load_all`, `handler` |
| 5 | The recording is decoded, mixed to mono and resampled to 16 kHz. | `svoice_service/audio.py`: `decode_audio` |
| 6 | SWave separates it in one pass over the whole recording. The tracks are the estimate of the model's last block. | `handler.py`: `run_inference`; `svoice/models/swave.py`: `SWave` |
| 7 | Each track is brought to -20 dBFS RMS, with peaks no higher than -1 dBFS. | `svoice_service/postprocess.py`: `normalize_audio` |
| 8 | Each track gets a score from 0 to 1: 30 % share of speech (Silero VAD), 50 % Whisper's average log-probability, 20 % Whisper's no-speech probability. A track with less than 5 % speech skips Whisper. If only one of the two works, a middle value stands in for the other; if neither does, the score is 0. | `handler.py`: `score_voice_confidence`; `svoice_service/postprocess.py`: `combine_confidence` |
| 9 | Tracks are sorted by score. From 0.3 up, a track is a main voice. | `svoice_service/postprocess.py`: `rank_tracks` |
| 10 | With an ElevenLabs key: main voices go through voice isolation, then transcription. | `svoice_service/elevenlabs.py`: `enhance_main_voices` |
| 11 | With known voices: ECAPA-TDNN turns each voice and each track into 192 numbers. A track gets the name of the closest voice if the cosine similarity is at least 0.25. | `handler.py`: `find_identities`; `svoice_service/postprocess.py`: `match_identities` |
| 12 | Tracks go back as base64 WAV with their scores, words, names and warnings. | end of `handler` in `handler.py` |
| 13 | The page checks the answer and lists main voices first. | `svoice-web/lib/worker.ts`: `parseWorkerOutput`, `groupTracks` |

The numbers in steps 7 to 11 are constants at the top of `svoice_service/postprocess.py`. I set them by hand.

## When something fails

- Steps 5 and 6 decide the job: if they fail, the answer is `{"error": "..."}`.
- Steps 8, 10 and 11 are extras. A failure adds a line to `warnings` in the answer, and the tracks are returned anyway. The web app does not show the warnings yet.
- Without a checkpoint the worker still starts, and every job says that the model is not loaded.

## Recorded demo

The demo has no server. The files it plays are made once, on any computer:

1. `scripts/make_recorded_demo.py` runs steps 5 to 7 on the four recordings in `svoice-web/public/samples`, with ffmpeg as the decoder. It writes every track and a manifest to `svoice-web/public/demo`.
2. It replaces steps 8 and 9 with a rule on loudness: a main voice is a track at most 10 dB quieter than the loudest one. Steps 10 and 11 are left out.
3. It reads the checkpoint with `svoice_service/safe_checkpoint.py`, which builds tensors and plain containers and nothing else that the file names. A checkpoint is a pickle, and an ordinary load can run code from it.
4. `npm run build:demo` checks the manifest and writes a static site. `.github/workflows/pages.yml` publishes it.

The worker does **not** use the safe loader, because it also accepts whole pickled modules. Only give it a checkpoint you trust.

## Training helpers

`training/` is separate from all of this. See [training/README.md](../training/README.md).
