# Dataset preparation

Training data is provided locally and excluded from Git. A pair package should contain the manifests, referenced audio, timing annotations, and a summary of its provenance and split policy.

    dataset/pairs/
    ├── train.jsonl
    ├── valid.jsonl
    ├── summary.json
    ├── audio/
    └── annotations/

Each JSONL record describes one paired training window. Preserve a stable pair ID, song key, source-recording identities, both audio paths and hashes, durations, phone intervals or supported pair targets, and any crop offsets. The trainer can then reproduce its targets and prevent leakage across song and recording splits.

## Before training

- Confirm every manifest path resolves on the training machine and every audio hash matches its source.
- Keep songs and source recordings disjoint between train and validation. If a study uses singer-disjoint splits, record and verify that policy too.
- Preserve the annotation version and label provenance. Store manifest hashes in the run configuration.
- Leave missing or zero-duration labels unknown. Do not fill them with older timestamps or interpolated boundaries.
- Do not pair repeated lyric units by text alone; retain their source positions where available.
- Treat agreement with machine-generated intervals as teacher agreement. Use independently reviewed intervals for claims about human accuracy.

Use a new package directory when changing label sources, pair construction, or split policy. Keep old packages as immutable experiment inputs so a resumed run cannot silently change its supervision.
