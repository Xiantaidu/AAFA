"""Evaluate and calibrate a boundary checkpoint on the held-out validation songs."""

# Support both direct CLI use and imports from the scripts package.
if __package__:
    from ._bootstrap import ROOT
else:
    from _bootstrap import ROOT


import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

import argparse  # noqa: E402
import hashlib  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from aafa.boundary_training import combined_boundary_metrics  # noqa: E402
from aafa.dataset import dump, records  # noqa: E402
from aafa.real_pair_finetune import (  # noqa: E402
    _resolve_manifest_paths, assert_pair_splits_disjoint, validate_phone_boundaries,
)
from aafa.robust_model import EditModel, Runtime  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", choices=("auto", "zh", "ja", "en"), default="zh")
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=[index / 20 for index in range(1, 20)])
    parser.add_argument("--window-seconds", type=float, default=10.)
    parser.add_argument("--window-step-seconds", type=float, default=8.)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.data = args.data.resolve(strict=True)
    train = list(records(args.data / "train.jsonl"))
    valid = list(records(args.data / "valid.jsonl"))
    _resolve_manifest_paths(train, args.data)
    _resolve_manifest_paths(valid, args.data)
    train_songs = {row["song_key"] for row in train}
    rows = [row for row in valid if row["song_key"] not in train_songs]
    if not rows:
        raise ValueError("No song-disjoint validation rows")
    assert_pair_splits_disjoint(train, rows)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = EditModel(args.device, "dual-cvec")
    model.restore(state.get("model", state))
    model.eval()
    runtime = Runtime(args.device, model, acceleration="torch", teacher_cache=True)
    report = validate_phone_boundaries(
        runtime, rows, args.language, thresholds=args.thresholds,
        window_seconds=args.window_seconds, window_step_seconds=args.window_step_seconds,
    )
    sweep = report["threshold_sweep"]
    best = max(sweep, key=lambda row: row["combined"]["f1"])
    per_edge = {edge: max(sweep, key=lambda row: row[edge]["f1"])
                for edge in ("onset", "offset")}
    report.update({
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "epoch": state.get("epoch"), "validation_data": str(args.data.resolve()),
        "best_shared_threshold": best["threshold"],
        "best_shared_combined": best["combined"],
        "best_per_edge_thresholds": {edge: value["threshold"] for edge, value in per_edge.items()},
        "best_per_edge_combined": combined_boundary_metrics({
            edge: value[edge] for edge, value in per_edge.items()
        }),
        "selection_scope": "validation calibration; not an independent test-set estimate",
    })
    dump(args.output, report)
    print("threshold combined_f1 onset_f1 offset_f1 precision recall")
    for row in sweep:
        metric = row["combined"]
        print(f"{row['threshold']:.2f} {metric['f1']:.4f} {row['onset']['f1']:.4f} "
              f"{row['offset']['f1']:.4f} {metric['precision']:.4f} {metric['recall']:.4f}")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
