# Training helpers

These are the helpers I wrote for one training attempt on a rented GPU machine in February 2026. The machine is gone, and no model from that run is used anywhere in this repository: the worker ran a community checkpoint instead.

I later moved the files here, took out everything that pointed at my machine, and repaired the watchdog. The repaired version is covered by tests, but it has not watched a real training run.

| File | What it does |
|------|--------------|
| `run_config.py` | The one place for the training parameters and the paths. |
| `upgrade_training.sh` | Builds the dataset: LibriSpeech voices mixed with WHAM! noise. |
| `training_watchdog.py` | Starts training, restarts it after a crash, lowers the learning rate on a plateau. |
| `watchdog_rules.py` | The decisions of the watchdog, as one function without side effects. |
| `train_process.py` | Starts, finds and stops the training process. |
| `metrics_server.py` | Runs on the training machine; serves metrics and the checkpoint as an HTTP API with a token. |
| `training_dashboard.py` | Runs on my computer; reads the machine over `gcloud compute ssh` and shows a page. |

## Order of use

```bash
LIBRISPEECH_DIR=/data/LibriSpeech bash training/upgrade_training.sh
python training/training_watchdog.py
```

The first start writes the parameters to `outputs/watchdog/training_params.json`. Edit that file to change them. The settings of each script are listed at its top. None has a default that points at a real machine.

## What was wrong with the first watchdog

- A restart used other parameters than the run it was watching, so it would have trained a different model. Both now use `run_config.py`.
- The learning-rate cut edited a config file, and then the rate on the command line won. Even with the new rate on the command line, resuming from `checkpoint.th` loads the optimizer and the old rate with it. A cut now continues from the best epoch with a new optimizer.
- A crash in the middle of an epoch was never restarted.
- The same plateau triggered a new cut every ten minutes.
- The disk clean-up looked for files that `train.py` does not write.
- It searched for the training process by name and could find its own shell.

## Limits

- `svoice/` and `train.py` are Meta's code as published. They expect the old package versions in `requirements.txt` (torchaudio 0.6, librosa 0.7), not the ones in the Dockerfile. torchaudio 0.6 has wheels up to Python 3.8 and these helpers need 3.7, so use Python 3.7 or 3.8 on the training machine. I have not run the helpers on those versions since the clean-up. `training_dashboard.py` runs on another computer and needs 3.9 or newer.
- Building the dataset also needs `nprirgen` from [ty274/rir-generator](https://github.com/ty274/rir-generator), which is not in `requirements.txt`.
- The background noise in the dataset plays at double speed. Meta's `scripts/make_dataset.py` always drops half of the noise samples, which is right for its default of 8 kHz and WHAM!'s 16 kHz files, but `upgrade_training.sh` asks for 16 kHz. I have not corrected this.
- The published data loader reads the targets `s1` to `s9` only. My attempt was set up for 10 speakers; the default here is 9, and more is refused.
- The command starts from random weights. To fine-tune an existing checkpoint, place it at `outputs/exp_watched/checkpoint.th` first. It needs the same model size, its epochs count towards the total, and training goes on at the learning rate stored in it until the first cut.
- If the loss turns into NaN during an epoch, `train.py` exits, so the watchdog sees a crash and not a diverged loss. It stops after four such exits in a row.
