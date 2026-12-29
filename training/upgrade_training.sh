#!/bin/bash
# Builds the training data: noisy, reverberant mixtures of LibriSpeech voices,
# made by Meta's scripts/make_dataset.py, with WHAM! background noise.
#
#   LIBRISPEECH_DIR=/data/LibriSpeech bash training/upgrade_training.sh
#
# LIBRISPEECH_DIR  required: holds train-clean-360, dev-clean and test-clean.
#                  make_dataset.py reads WAV only, so convert the FLAC files first.
# WHAM_DIR         where the noise is or will be downloaded (17 GB zip).
#                  Default: ~/wham_noise
# PYTHON           default: python3
#
# The number of speakers, the sample rate and the output folder come from the
# parameters in run_config.py. An existing dataset in that folder is replaced.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
WHAM_DIR=${WHAM_DIR:-$HOME/wham_noise}
LIBRISPEECH_DIR=${LIBRISPEECH_DIR:?Set LIBRISPEECH_DIR, see the top of this script}

param() { "$PYTHON" training/run_config.py "$1"; }
OUT=$(param dataset)
SPEAKERS=$(param speakers)
SAMPLE_RATE=$(param sample_rate)
LOG=$("$PYTHON" -c 'import sys; sys.path.insert(0, "training"); import run_config; print(run_config.DATASET_LOG)')

log() { echo "[$(date '+%H:%M:%S')] $1" | tee -a "$LOG"; }

for part in train-clean-360 dev-clean test-clean; do
    if [ -z "$(find "$LIBRISPEECH_DIR/$part" -name '*.wav' -print -quit)" ]; then
        echo "No WAV files in $LIBRISPEECH_DIR/$part" >&2
        exit 1
    fi
done

# ── WHAM! noise ──
if [ ! -d "$WHAM_DIR" ]; then
    log "Downloading WHAM! noise (17 GB)"
    mkdir -p "$WHAM_DIR.partial"
    wget -c -q --show-progress -O "$WHAM_DIR.partial/wham_noise.zip" \
        "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip"
    unzip -q -o "$WHAM_DIR.partial/wham_noise.zip" -d "$WHAM_DIR.partial"
    rm "$WHAM_DIR.partial/wham_noise.zip"
    mv "$WHAM_DIR.partial" "$WHAM_DIR"
fi
NOISE_DIR=$(find "$WHAM_DIR" -type d -name tr -print -quit)
if [ -z "$NOISE_DIR" ]; then
    echo "No tr/ folder with noise in $WHAM_DIR" >&2
    exit 1
fi

# ── Mixtures ──
generate() {  # <LibriSpeech part> <split> <number of mixtures>
    log "Generating $OUT/$2: $3 mixtures of $SPEAKERS speakers"
    rm -rf "${OUT:?}/$2"
    mkdir -p "$OUT/$2"
    "$PYTHON" scripts/make_dataset.py \
        --in_path "$LIBRISPEECH_DIR/$1" \
        --out_path "$OUT/$2" \
        --noise_path "$NOISE_DIR" \
        --num_of_speakers "$SPEAKERS" \
        --num_of_scenes "$3" \
        --sec 4 --sr "$SAMPLE_RATE" 2>&1 | tee -a "$LOG"

    # The file lists that the data loader reads.
    "$PYTHON" -m svoice.data.audio "$OUT/$2/mix" > "$OUT/$2/mix.json"
    for i in $(seq 1 "$SPEAKERS"); do
        "$PYTHON" -m svoice.data.audio "$OUT/$2/s$i" > "$OUT/$2/s$i.json"
    done
}
generate train-clean-360 tr 20000
generate dev-clean vl 3000
generate test-clean ts 3000

# train.py separates these every few epochs, so that there is something to listen to.
"$PYTHON" -c 'import json, sys
json.dump(json.load(open(sys.argv[1]))[:5], open(sys.argv[2], "w"), indent=4)' \
    "$OUT/ts/mix.json" "$OUT/samples.json"

log "Dataset ready. Next: python training/training_watchdog.py"
