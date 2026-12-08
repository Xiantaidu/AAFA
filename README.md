# AAFA

AAFA learns a time mapping between two performances of the same vocal material. Given a reference recording and a performance recording, its own model returns frame-level source times and marks unsupported spans explicitly.

## Features

- Paired-audio training with resumable checkpoints and song-disjoint validation.
- Model inference for short vocal clips, with optional affine decoding and predicted phone-boundary guidance.
- Audio, timing, phone-type, and phone-boundary augmentation and supervision.
- Data preparation helpers, evaluation utilities, and tests.

## Project layout

- aafa/: model, feature extraction, training logic, inference runtime, and augmentation.
- training/: training command entry points.
- inference/: alignment command entry points.
- preprocessing/: optional data preparation commands.
- scripts/: review, evaluation, and audit utilities.
- docs/: installation, data format, training, and evaluation guides.
- tests/: model and data-processing tests.

Training audio, pair manifests, checkpoints, and generated reports are supplied locally and are not distributed with the source.

## Install

Use Python 3.10 or newer. Install AAFA and the test dependencies with:

    python -m pip install -e ".[test]"

Optional extras are available for Parquet data, pinyin MIDI generation, and report plots:

    python -m pip install -e ".[data,pinyin,reports]"

The model needs ContentVec weights and a compatible pretrained JEBF checkpoint. Fetch the ContentVec weights with:

    python -m aafa weights

Set the JEBF checkpoint path before training or inference:

    $env:AAFA_BASE_CHECKPOINT = (Resolve-Path './weights/aafa_jebf_base.pt').Path

See [local dependencies](docs/LOCAL_DEPENDENCIES.md) for weight setup.

## Prepare data

Create a local pair package with song-disjoint train.jsonl and valid.jsonl manifests. Each record must identify the song and both recordings, point to local audio and timing annotations, and contain the supported pair targets required by the trainer. Preserve source identities, annotation provenance, audio hashes, and the split policy. See [dataset preparation](docs/DATASET_PREPARATION.md) for the package layout and checks.

## Train

Start a run from the pretrained base:

    python -m training.train_real_pairs --data dataset/pairs --run-dir outputs/example --from-pretrained-base --no-replay --epochs 6 --device cuda --save-every-steps 1000

Resume an interrupted run with the same data and settings:

    python -m training.train_real_pairs --data dataset/pairs --run-dir outputs/example --resume --no-replay --epochs 6 --device cuda --save-every-steps 1000

For options and boundary-head training, see [paired training](docs/PAIRED_TRAINING.md) and [phone-boundary training](docs/BOUNDARY_TRAINING.md).

## Run inference

Provide a trained checkpoint and two matching vocal clips, each at most 40 seconds:

    python -m inference.robust_aafa align --checkpoint outputs/example/best.pt --teacher audio/reference.wav --student audio/performance.wav --decoder affine --boundary-guidance-weight 0.25 --device cuda --out outputs/alignment.json

The initial boundary-guidance weight is 0.25 when the checkpoint includes a trained phone-boundary head. It is an operating setting, not a validated optimum. Use weight 0 only for a clearly labeled comparison.

The JSON output includes the shared frame times, mapped student source times, a support mask, and alignment evidence. A null source time marks a frame the model could not support; evidence values are not calibrated probabilities. AAFA returns the alignment itself and does not render or transform audio.

## Evaluation

The paired validator compares predictions with the supplied held-out timing labels. Report this as label or teacher agreement unless the reference intervals have been independently checked by a human. Keep held-out songs and recordings separate from training. See [phone-type generalization](docs/PHONE_TYPE_GENERALIZATION.md) for multilingual evaluation requirements.

## License

AAFA is distributed under the Apache License 2.0; see [LICENSE](LICENSE). The vendored JEBF-compatible components and pinyin inventory retain their MIT attribution in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
