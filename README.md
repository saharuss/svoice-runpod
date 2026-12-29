# svoice-runpod

A serverless GPU worker and a web app around Meta's [SVoice](https://github.com/facebookresearch/svoice) model: one recording with several people talking goes in, one track per voice comes out.

**Recorded demo:** <https://saharuss.github.io/svoice-runpod/>. It plays four short mixtures and every track the real model made from them, weak ones included. It does not run the model, take uploads, transcribe or match voices.

## What I built and what is Meta's

| Meta's (upstream) | Mine |
|---|---|
| The SWave model and the paper behind it | The RunPod worker: [`handler.py`](handler.py), [`svoice_service/`](svoice_service/), [`Dockerfile`](Dockerfile) |
| Training, evaluation and dataset code: `svoice/`, `train.py`, `conf/`, `scripts/make_dataset.py` | After the model: loudness, a voice score from Silero VAD and Whisper, optional ElevenLabs clean-up and transcription, optional matching with known voices |
| The debug dataset, `img/`, the contribution files | The web app: [`svoice-web/`](svoice-web/) |
| The licence, and [their README](README.upstream.md) | [Training helpers](training/), tests, CI, the recorded demo |

I changed one value in Meta's code: the default sample rate in `conf/config.yaml`, from 8 to 16 kHz.

## How a request travels

```mermaid
flowchart LR
  B[Browser] -->|recording, base64| N[Next.js route<br/>/api/separate]
  N -->|job| Q[RunPod queue]
  Q --> W[GPU worker<br/>handler.py]
  W -.->|main voices, only with a key| E[ElevenLabs]
  E -.-> W
  W -->|tracks, scores, words| S[Next.js route<br/>/api/status]
  S -->|asked every 2 s| B
```

[docs/architecture.md](docs/architecture.md) goes through the steps, with the file and function for each.

## Run it

**The web app with the recorded demo.** No keys and no GPU. Needs Node 22.12+ or 24.

```bash
cd svoice-web
npm ci
NEXT_PUBLIC_DEMO_MODE=recorded npm run dev   # http://localhost:3000
```

**The tests.** Python 3.10 or newer, from the root of the repo. The tests of the worker also need torch; without it they are skipped.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
ruff check . && python -m pytest
(cd svoice-web && npm ci && npm test)
```

**Live separation.** You need a RunPod account and an SVoice checkpoint; none is included.

1. Build the image, push it and create an endpoint: [docs/deploy-runpod.md](docs/deploy-runpod.md).
2. Connect the web app to it:

```bash
cd svoice-web
npm ci
cp .env.example .env.local   # fill in RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID
npm run dev
```

On every push, the workflows in [`.github/workflows`](.github/workflows/) run the linters and tests, build both versions of the web app, and build the Docker image without publishing it. A second workflow publishes the recorded demo.

## Limits

- **No evaluation.** I have not measured how well the tracks are separated or how often a voice is matched correctly. The results table in Meta's README is theirs.
- **The checkpoint is not mine, and it is an early one.** The demo's tracks were made with the 7-speaker checkpoint of [svoice_demo](https://github.com/muhammad-ahmed-ghani/svoice_demo) (not included here). Its author trained it for 31 epochs on LibriMix, calls it an intermediate checkpoint, and [says](https://huggingface.co/spaces/ahmedghani/svoice_demo) that it does not perform well at 16 kHz, the rate used here. It always returns seven tracks, whatever the number of people.
- **Hand-set numbers.** The weights and thresholds of the voice score and the voice matching are my choices, not calibrated. The score is not a probability.
- **The demo uses a simpler rule.** It marks main voices by loudness alone. On the recordings with four and with five speakers it marks six tracks.
- **Not run on a GPU since the clean-up.** The worker's tests run on a CPU, with random weights and with stand-ins for Whisper, Silero VAD, RunPod and ElevenLabs. The demo's tracks do come from the real checkpoint, through a script.
- **Cold start.** A new worker loads four models before its first job. I have no timing for it.
- **Size.** The web app accepts 3.3 MB per request, because Vercel stops at 4.5 MB and base64 adds a third.
- **Privacy.** Recordings go to RunPod. With an ElevenLabs key set, the main voices go to ElevenLabs too.
- **No login.** The API routes limit requests per address, which does not protect a RunPod balance.

## History

The first version is 28 commits between 12 and 16 February 2026, from before I used Claude Code. In December 2026 I had Claude Code clean it up: it removed dead infrastructure and added tests, CI and the recorded demo, in separate commits.

## Licence and credit

The code is under [CC BY-NC-SA 4.0](LICENSE), because it is a derivative of [facebookresearch/svoice](https://github.com/facebookresearch/svoice): no commercial use, and changes stay under the same licence. The model and the method are by Eliya Nachmani, Yossi Adi and Lior Wolf:

```bibtex
@inproceedings{nachmani2020voice,
  title={Voice Separation with an Unknown Number of Multiple Speakers},
  author={Nachmani, Eliya and Adi, Yossi and Wolf, Lior},
  booktitle={Proceedings of the 37th international conference on Machine learning},
  year={2020}
}
```

The recordings in the web app are not mine: they come from Meta's debug set, from svoice_demo and from LibriSpeech (CC BY 4.0). [svoice-web/README.md](svoice-web/README.md#where-the-recordings-come-from) lists the source and licence of each.
