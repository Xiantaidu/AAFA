# Weights and local data

AAFA contains its own model, training, inference, and audio-processing code. It does not import another alignment project's Python modules. The JEBF-compatible backbone code used by AAFA is under aafa/backbones/ and retains its MIT attribution in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Model weights

The ContentVec checkpoint is downloaded and SHA-256 checked by:

    python -m aafa weights

Training and model inference also require a compatible pretrained JEBF checkpoint. Place it at weights/aafa_jebf_base.pt or set AAFA_BASE_CHECKPOINT to its local path. Keep both checkpoints out of Git. New training configurations record the selected base checkpoint path and hash.

## Pair data

The source package does not include training audio, TextGrids, pair manifests, feature caches, checkpoints, or generated reports. Place local manifests and data under dataset/, checkpoints under weights/, and run artifacts under outputs/. These folders are ignored by Git.

Optional preprocessing commands accept paths to user-supplied data. Install the matching extras with pip install -e ".[data,pinyin,reports]" when needed.
