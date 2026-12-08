"""Evaluate an AAFA checkpoint on paired real recordings, grouped by song."""

import argparse
from pathlib import Path
import json
import torch
from .dataset import OUT, ROOT, dump, records
from .real_pair_finetune import (
    _resolve_manifest_paths, annotation_reference, validate,
)
from .robust_model import EditModel, Runtime


def _format_mae(value):
    return "n/a" if value is None else f"{value:.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=OUT / "aafa_dual_cvec" / "best.pt"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "pairs")
    parser.add_argument(
        "--pretraining-manifest", type=Path,
        help="optional JSONL manifest used to report overlap with pretraining recordings",
    )
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--boundary-guidance-weight", type=float, default=0.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    args.data = args.data.resolve(strict=True)
    if (not torch.isfinite(torch.tensor(args.boundary_guidance_weight))
            or not 0.0 <= args.boundary_guidance_weight <= 2.0):
        parser.error("--boundary-guidance-weight must be in [0, 2]")
    guidance_suffix = (
        f"_boundary_{args.boundary_guidance_weight:g}"
        if args.boundary_guidance_weight > 0 else ""
    )
    if args.out is None:
        args.out = OUT / f"{args.data.name}_{args.split}_validation{guidance_suffix}.json"
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "aafa-voiced-edit-dual-cvec-v1":
        raise ValueError("Expected the dual-cvec AAFA checkpoint")
    net = EditModel(args.device, "dual-cvec")
    net.restore(checkpoint)
    net.eval()
    runtime = Runtime(
        args.device, net, acceleration="torch", teacher_cache=True,
        boundary_guidance_weight=args.boundary_guidance_weight,
    )
    rows = list(records(args.data / f"{args.split}.jsonl"))
    _resolve_manifest_paths(rows, args.data)
    if not rows:
        raise ValueError(f"The {args.split} pair split is empty: {args.data}")
    pretraining_rows = (
        list(records(args.pretraining_manifest)) if args.pretraining_manifest else []
    )
    pool_ids = {row.get(key) for row in pretraining_rows for key in ("source_id", "id")
                 if row.get(key)}
    pool_md5 = {row.get("source_md5") for row in pretraining_rows if row.get("source_md5")}
    evaluation_song_keys = {row["song_key"] for row in rows}
    pool_song_keys = {row["song_key"] for row in pretraining_rows if row.get("song_key")}
    train_path = args.data / "train.jsonl"
    train_rows = list(records(train_path)) if train_path.is_file() else []
    _resolve_manifest_paths(train_rows, args.data)
    train_song_keys = {row["song_key"] for row in train_rows}
    if train_song_keys & evaluation_song_keys:
        raise ValueError("Training and evaluation pair splits share song keys")
    train_recordings = {
        row[key]
        for row in train_rows
        for key in ("a_source_md5", "b_source_md5")
        if row.get(key)
    }
    evaluation_recordings = {
        row[key]
        for row in rows
        for key in ("a_source_md5", "b_source_md5")
        if row.get(key)
    }
    recording_overlap = train_recordings & evaluation_recordings
    train_singers = {
        row[f"{side}_singer"]
        for row in train_rows
        for side in ("a", "b")
        if row.get(f"{side}_singer") is not None
    }
    evaluation_singers = {
        row[f"{side}_singer"]
        for row in rows
        for side in ("a", "b")
        if row.get(f"{side}_singer") is not None
    }
    singer_overlap = train_singers & evaluation_singers
    result = validate(runtime, rows)
    lines = [
        "# Paired recording validation",
        "",
        f"Checkpoint epoch {checkpoint['epoch']}, {len(rows)} independent recording pairs over {len(result['by_song'])} songs in the {args.split} split.",
        f"Song-macro A→B hit@50 ms {result['song_macro_a_to_b_hit50']:.1%}, coverage {result['song_macro_a_to_b_coverage']:.1%}, MAE {_format_mae(result['song_macro_a_to_b_mae_ms'])} ms.",
        f"Song-macro reverse B→A hit@50 ms {result['song_macro_b_to_a_hit50']:.1%}.",
        "",
        "| Held-out song | A→B pairs’ anchors | A→B hit@50ms | coverage | MAE ms | B→A hit@50ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for song, v in result["by_song"].items():
        a = v["a_to_b"]
        b = v["b_to_a"]
        lines.append(
            f"| {song} | {a['anchors']} | {a['hit50']:.1%} | {a['coverage']:.1%} | {_format_mae(a['mae_ms'])} | {b['hit50']:.1%} |"
        )
    result.update(
        checkpoint_epoch=checkpoint["epoch"],
        checkpoint=str(args.checkpoint.resolve()),
        pair_count=len(rows),
        evaluation_split=args.split,
        source_song_count=result["songs"],
        song_overlap_with_real_pair_training=len(train_song_keys & evaluation_song_keys),
        recording_overlap_with_real_pair_training=(
            len(recording_overlap) if train_recordings and evaluation_recordings else None
        ),
        singer_overlap_with_real_pair_training=(
            len(singer_overlap) if train_singers and evaluation_singers else None
        ),
        song_overlap_with_pretraining=(
            len(evaluation_song_keys & pool_song_keys) if args.pretraining_manifest else None
        ),
        validation_source_clip_overlap_with_pretraining=(
            sum(1 for row in rows for side in ("a", "b")
                if row[f"{side}_id"] in pool_ids)
            if args.pretraining_manifest else None
        ),
        validation_raw_recording_overlap_with_pretraining=(
            len({row[f"{side}_source_md5"] for row in rows for side in ("a", "b")}
                & pool_md5)
            if args.pretraining_manifest else None
        ),
        model_inputs="dual cvec",
        boundary_guidance_weight=args.boundary_guidance_weight,
        metrics_reference=annotation_reference(rows),
        device=str(args.device),
        teacher_cache={
            "hits": runtime.fs.cache_hits,
            "misses": runtime.fs.cache_misses,
        },
    )
    dump(args.out, result)
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
