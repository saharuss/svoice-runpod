# svoice-web

The browser side of svoice: drop in a recording where several people speak at once, get one track per voice back. It is a Next.js 16 app that talks to the RunPod worker in [`../handler.py`](../handler.py).

The separation model is not mine. It is SVoice (SWave) by Eliya Nachmani, Yossi Adi and Lior Wolf, published by Meta as [facebookresearch/svoice](https://github.com/facebookresearch/svoice) under CC BY-NC-SA 4.0. This app is under the same licence, and both sites say so in the footer.

The same source builds two sites:

| | Command | Needs |
|---|---|---|
| **Live app** | `npm run build && npm start` | a Node server and your own RunPod endpoint |
| **Recorded demo** | `npm run build:demo` | nothing, it is a static folder |

## What the live app does

1. The page reads a WAV, MP3, M4A or FLAC file and posts it as base64 to `/api/separate`. Voice identities (a name and a short clip per person) go in the same request.
2. `/api/separate` checks the request and queues a job on RunPod. The API key stays on the server.
3. The page asks `/api/status` every two seconds, for up to ten minutes. While the job is in the queue it says that a worker may still have to start.
4. Tracks that the worker marks with `is_main` are listed under Main Voices, the rest under Other Tracks. If the worker sent word timings, the words light up during playback.

`/dev` is a dashboard for a training run. It shows what [`metrics_server.py`](../training/metrics_server.py) reports, or a "not configured" message.

## Run it with your own GPU endpoint

You need Node 22.12+ or 24 and a RunPod serverless endpoint that runs the worker from this repo. The model checkpoint is not included. [`docs/deploy-runpod.md`](../docs/deploy-runpod.md) describes the endpoint.

```bash
npm ci
cp .env.example .env.local   # then fill in the two RUNPOD_ values
npm run dev                  # http://localhost:3000
```

| Variable | Needed for | Meaning |
|---|---|---|
| `RUNPOD_API_KEY` | separation | RunPod API key, read on the server only |
| `RUNPOD_ENDPOINT_ID` | separation | Id of the serverless endpoint |
| `TRAINING_METRICS_URL` | `/dev` | Base URL of the machine that runs `training/metrics_server.py`, for example `http://localhost:8080` |
| `TRAINING_METRICS_TOKEN` | `/dev` | The token `metrics_server.py` was started with; it refuses requests without one |
| `NEXT_PUBLIC_TRAINING_DASHBOARD` | optional | `1` shows the link to `/dev` on the home page |
| `NEXT_PUBLIC_DEMO_MODE` | recorded demo | `recorded` builds the static demo instead of the live app |
| `NEXT_PUBLIC_BASE_PATH` | optional | Path the site is served under, for example `/svoice-runpod` |

The `NEXT_PUBLIC_` values are compiled into the page, so they take effect at the next build.

## The recorded demo

`npm run build:demo` writes a static site to `out/`, made for GitHub Pages under `/svoice-runpod`. It plays files that [`scripts/make_recorded_demo.py`](../scripts/make_recorded_demo.py) produced beforehand with the real model, so it has no upload, no voice identities, no API routes and no `/dev`.

A static export cannot contain API routes that read the request. The files that need a server are therefore named `*.live.ts` or `*.live.tsx`, and the demo's page is `app/page.demo.tsx`. `next.config.ts` sets `pageExtensions` so that each build only sees its own set.

To work on the demo page: `NEXT_PUBLIC_DEMO_MODE=recorded npm run dev`.

To make the files again with your own checkpoint, from the root of the repo:

```bash
python scripts/make_recorded_demo.py /path/to/checkpoint.th
```

It needs torch, numpy and ffmpeg, and runs on a CPU. It writes every output track of every sample, whatever it sounds like, and prints the levels.

### Manifest format

`public/demo/manifest.json` lists what the demo plays. It is read at build time. The build stops with a message that names the field or the file if something is wrong or missing. An empty `samples` list is allowed.

```json
{
  "model": {
    "name": "SWave",
    "speakers": 7,
    "sample_rate": 16000,
    "parameters_millions": 7.64,
    "note": "The checkpoint is the one published with svoice_demo; it is not included."
  },
  "generated": "2026-01-31",
  "samples": [
    {
      "id": "two-speakers",
      "title": "2 Speakers",
      "mixture": "demo/two-speakers/mixture.m4a",
      "seconds": 5.5,
      "speakers_in_mixture": 2,
      "tracks": [
        {
          "index": 1,
          "file": "demo/two-speakers/track-1.m4a",
          "rms_db": 31.1,
          "active_ratio": 0.81,
          "is_main": true
        }
      ]
    }
  ]
}
```

| Field | Rule |
|---|---|
| `model.note` | Shown in the footer. Say here how `is_main` was decided if it was not the worker's own rule. |
| `generated` | Date as `YYYY-MM-DD`. May be `null` only while `samples` is empty. |
| `id` | Unique in the list. |
| `mixture`, `file` | Path relative to `public/`, starting with `demo/`. Letters, digits, `_` and `-` only, plus one file extension. The base path is added by the page. |
| `seconds` | Length of the mixture, greater than 0. |
| `index` | Output channel of the model, counted from 1 and unique in the sample. |
| `rms_db` | RMS level of the model's raw output in dB, before loudness normalisation. The model's output scale is arbitrary, so values above 0 are normal; the page shows the difference to the loudest track. It must be a number, so write a floor such as `-120` for a silent track. |
| `active_ratio` | Share of 20 ms frames above an energy threshold, from 0 to 1. The script uses 30 dB below the level of the loudest track of the sample. |
| `is_main` | `true` puts the track under Main Voices. The script marks tracks at most 10 dB quieter than the loudest one. Tracks keep the order of the list inside each group. |

## Limits

- **Upload: 3.3 MB** for the recording and all identity clips together. Vercel Functions accept [4.5 MB per request](https://vercel.com/docs/functions/limitations#request-body-size) and base64 adds a third. The browser and the API route both check this. The arithmetic is in `lib/upload-limit.ts`.
- **Long recordings can still fail.** The worker returns every track as uncompressed WAV, which is about 300 KB of JSON per second of audio with seven tracks. A small MP3 can be many minutes long. I have not measured where RunPod stops accepting the result, and the page does not check the duration.
- **The API routes have no login.** They check type and size and count requests per client address, but the counters live in the memory of one server instance. They do not protect your RunPod balance, so set a maximum number of workers on the endpoint before you make a deployment public.
- **Recordings leave your machine.** They go to RunPod, and if the worker has an ElevenLabs key, the main voices go to ElevenLabs too.
- **Sample rate.** `2people.wav` is an 8 kHz recording that the worker resamples to the model's 16 kHz. The other three samples are 16 kHz.

## Where the recordings come from

The files in `public/samples` are short test mixtures. Two were made by others and are byte for byte the same as their source. Two are built by [`scripts/make_sample_mixtures.py`](../scripts/make_sample_mixtures.py) from LibriSpeech, and that script lists the utterances. `public/demo` holds all four again as AAC, with the tracks the model made from them.

| File | Source | Licence |
|---|---|---|
| `2people.wav` | `dataset/debug/mix/1919-142785-0045_6319-275224-0016.wav` in this repo, from [facebookresearch/svoice](https://github.com/facebookresearch/svoice). The names are those of [LibriSpeech](https://www.openslr.org/12) recordings. | CC BY-NC-SA 4.0; LibriSpeech itself is CC BY 4.0 |
| `4people.wav`, `5people.wav` | Seven seconds each of four and of five utterances from [LibriSpeech](https://www.openslr.org/12) test-clean (Panayotov et al.), one per speaker, added at equal level | CC BY 4.0 |
| `7people.wav` | `samples/mixture1.wav` in [svoice_demo](https://github.com/muhammad-ahmed-ghani/svoice_demo) | CC BY-NC-SA 4.0 for that repository |

## Deploying

The recorded demo is published to GitHub Pages by `.github/workflows/pages.yml`. The live app runs on any host for Next.js; I used Vercel. `vercel.json` switches off Vercel's automatic deploys from GitHub, so deploy with the Vercel CLI, or remove that setting to deploy on every push.

## Checks

```bash
npm run lint
npx tsc --noEmit
npm test            # Vitest; no request leaves the machine
npm run build
npm run build:demo
```

The tests cover the size arithmetic, the grouping, the manifest parser, the polling, the rate limiter and the API routes with RunPod replaced by a mock. There are no browser tests.
