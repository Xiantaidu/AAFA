# Paired training

AAFA trains from paired vocal clips that contain the same sung material. The model learns a monotone time mapping from supported timing targets. The repository includes the training loop, feature extraction, audio augmentation, checkpointing, and paired-clip validation.

## Pair package

The package directory must contain train.jsonl and valid.jsonl. Keep songs and source recordings disjoint across those splits. Each pair record needs stable pair and song identities, paths to both recordings, durations, supported phone intervals or pair targets, and the provenance required to reproduce the labels. Relative paths should be rooted in the supplied package; absolute paths are also accepted. Keep the audio and annotation files alongside the manifests or point to their local locations.

See [dataset preparation](DATASET_PREPARATION.md) for an example directory layout and the split requirements.

## Start a run

Set the pretrained base checkpoint, then start paired training:

    $env:AAFA_BASE_CHECKPOINT = (Resolve-Path './weights/aafa_jebf_base.pt').Path
    python -m training.train_real_pairs --data dataset/pairs --run-dir outputs/example --from-pretrained-base --epochs 6 --device cuda --save-every-steps 1000

The command saves resumable state, the selected model, configuration, and validation reports under the run directory. A resume compares the saved configuration with the current settings and stops when they differ, so use the same run directory and settings:

    python -m training.train_real_pairs --data dataset/pairs --run-dir outputs/example --resume --epochs 6 --device cuda --save-every-steps 1000

Use a new run directory when changing the pair manifests, supervision, optimizer, or validation settings. The checkpoint configuration records the split identities, label provenance, and the validation protocol.

## Phone-type and boundary supervision

Phone-type supervision accepts supported language inventories and ignores unknown or unsupported intervals. The label definition must be consistent across languages before interpreting cross-language scores. Phone-boundary supervision learns onset and offset events from supplied phone intervals; unsupported regions remain unknown.

Start a boundary-only run from a selected alignment checkpoint with a fresh output directory:

    python -m training.train_real_pairs --data dataset/pairs --init-checkpoint outputs/example/best.pt --run-dir outputs/boundary-run --boundary-only --boundary-head conv3 --phone-boundary-weight 0.10 --phone-type-language zh --epochs 2 --device cuda --save-every-steps 1000

See [phone-boundary training](BOUNDARY_TRAINING.md) and [phone-type generalization](PHONE_TYPE_GENERALIZATION.md) for target construction and evaluation guidance.

## Validation and inference

Training checkpoint selection retains its paired-clip protocol with boundary guidance weight 0. For a standalone validation with the initial inference guidance setting, record weight 0.25 explicitly:

    python -m aafa.real_pair_validation --checkpoint outputs/example/best.pt --data dataset/pairs --split valid --boundary-guidance-weight 0.25 --device cuda --out outputs/example/validation.json

For a pair of standalone recordings, use the model's own output:

    python -m inference.robust_aafa align --checkpoint outputs/example/best.pt --teacher audio/reference.wav --student audio/performance.wav --decoder affine --boundary-guidance-weight 0.25 --device cuda --out outputs/alignment.json

When a checkpoint has a trained boundary head, inference uses guidance weight 0.25 by default. This is an initial operating value; standalone validation must record it with the reported metrics. A score against machine-generated labels measures agreement with those labels, not manual timing accuracy.
