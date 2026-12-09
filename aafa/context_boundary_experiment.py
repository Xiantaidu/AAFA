"""Controlled frozen-JEBF versus projection boundary heads and timing evaluation."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from tqdm import tqdm

from .alignment_challenge import (
    anchors, assert_disjoint, error_summary, make_case, rejection_points, select_by_song,
)
from .boundary_training import combined_boundary_metrics
from .checkpointing import checkpoint
from .dataset import dump, records
from .phone_types import (
    BOUNDARY_TARGET_VERSION, PhoneBoundaryHead, boundary_event_metrics,
    boundary_metrics_from_counts, boundary_pair_prior, boundary_probability_peaks,
    phone_boundary_loss, phone_boundary_targets,
)
from .real_pair_finetune import _feature_path, _resolve_manifest_paths
from .robust_model import EditModel, Runtime
from .partial_audio import decode

VERSION = "paired-boundary-context-v1"
SOURCES = ("projection", "backbone")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(args, state):
    output = args.run_dir / "data"
    output.mkdir(parents=True)
    training = list(records(args.data / "train.jsonl"))
    development = list(records(args.data / "valid.jsonl"))
    testing = list(records(args.test_manifest))
    real = list(records(args.real_manifest))
    for rows, root in (
        (training, args.data), (development, args.data),
        (testing, args.test_manifest.parent), (real, args.real_manifest.parent),
    ):
        _resolve_manifest_paths(rows, root)
    for rows in (development, testing, real):
        assert_disjoint(training, rows, _feature_path)
    assert_disjoint(development, testing, _feature_path)
    saved_songs = set(state.get("config", {}).get("train_song_keys", []))
    if not saved_songs:
        raise ValueError("Initializer must record train_song_keys for leakage checks")
    for rows in (development, testing, real):
        if saved_songs & {row["song_key"] for row in rows}:
            raise ValueError("Evaluation overlaps initializer training songs")
    selected = {
        "train": select_by_song(training, args.train_pairs),
        "dev": select_by_song(development, args.dev_pairs),
        "test": select_by_song(testing, args.test_pairs),
        "real": real,
    }
    cases = {}
    for split, rows in selected.items():
        cases[split] = []
        for index, row in enumerate(tqdm(rows, desc=f"Prepare {split}", ascii=True)):
            variants = (["warp" if index % 2 else "clean"] if split == "train"
                        else ["clean"] if split == "real"
                        else ["clean", "shift", "warp", "delete", "insert"])
            other = next((r for r in rows if r["song_key"] != row["song_key"]), None)
            for variant in variants:
                if variant == "insert" and other is None:
                    raise ValueError("Insertion evaluation needs at least two held-out songs")
                case = make_case(
                    row, variant, split, output, _feature_path,
                    language="ja" if split == "real" else "zh",
                    distractor=_feature_path(other["b_feature_path"]) if other else None,
                )
                if case is not None:
                    cases[split].append(case)
    provenance = {
        "version": VERSION, "initializer_sha256": sha256(args.init_checkpoint),
        "source_manifests": {str(path.resolve()): sha256(path) for path in (
            args.data / "train.jsonl", args.data / "valid.jsonl", args.test_manifest, args.real_manifest,
        )},
        "reference": {"dev": "supplied timing labels with known waveform transforms",
                      "test": "held-out songs with known waveform transforms",
                      "real": "independent paired performances with machine-generated labels"},
        "split_guard": "song keys, source paths, available audio hashes and initializer song keys",
        "pretraining_scope": "Does not establish absence from upstream feature-model pretraining",
        "training_sampling": "song-stratified; alternating clean / exact resampling; same for both heads",
        "boundary_score_scope": "per ordered pair, side and edge; conditional on the other audio",
    }
    dump(output / "manifest.json", {"provenance": provenance, "cases": cases})
    return cases, provenance


def initialize_heads(model, seed):
    dimensions = {"projection": model.base.proj[-1].out_features, "backbone": model.base.dim}
    if len(set(dimensions.values())) != 1:
        raise ValueError("Controlled comparison requires equal head input dimensions")
    torch.manual_seed(seed)
    prototype = PhoneBoundaryHead(dimensions["projection"]).to(model.offset.device)
    return {source: deepcopy(prototype) for source in SOURCES}


@torch.no_grad()
def pair_features(runtime, case):
    return tuple(runtime.teacher({"path": Path(case[side + "_path"])}) for side in ("a", "b"))


@torch.no_grad()
def head_inputs(model, teacher, student):
    projected = tuple(projection(torch.as_tensor(
        features.x, device=model.offset.device, dtype=torch.float32,
    )) for projection, features in (
        (model.base.proj, teacher), (model.base.backbone.audio_input_proj, student),
    ))
    return {"projection": projected, "backbone": model.base.contextual_frames(teacher, student)}


def train_pair(runtime, case, heads, optimizers):
    features = pair_features(runtime, case)
    inputs = head_inputs(runtime.model, *features)
    targets = [phone_boundary_targets(
        feat.t, [(start, end) for _, start, end in case["phones_" + side]], 1.,
    ) for feat, side in zip(features, ("a", "b"))]
    losses = {}
    for source in SOURCES:
        optimizer = optimizers[source]
        optimizer.zero_grad(set_to_none=True)
        loss = torch.stack([phone_boundary_loss(heads[source](frames), target)
                            for frames, target in zip(inputs[source], targets)]).mean()
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite {source} loss: {case['id']}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads[source].parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses[source] = float(loss.detach())
    return losses


def blank_group():
    return {"errors": [], "rejected": 0, "reject_points": 0,
            "boundary": {edge: Counter() for edge in ("onset", "offset")}}


def add_mapping(group, case, axes=None):
    truth = anchors(case)
    for side_index, side in enumerate(("a", "b")):
        query = truth[:, side_index]
        desired = truth[:, 1-side_index]
        if axes is None:
            duration = case[("b" if side == "a" else "a") + "_duration"]
            predicted = np.where((query >= 0) & (query <= duration + 1e-10), query, np.nan)
        else:
            predicted, _ = axes[side_index].query(query)
        group["errors"].extend((abs(predicted - desired) * 1000).tolist())
        reject = rejection_points(case, side)
        if axes is None:
            predicted_reject = np.where((reject >= 0) & (reject <= duration + 1e-10), reject, np.nan)
        else:
            predicted_reject, _ = axes[side_index].query(reject)
        group["rejected"] += int((~np.isfinite(predicted_reject)).sum())
        group["reject_points"] += len(reject)


def add_boundaries(group, case, features, probabilities):
    for side, feat, probability in zip(("a", "b"), features, probabilities):
        intervals = [(start, end) for _, start, end in case["phones_" + side]]
        known = np.zeros(len(feat.t), dtype=bool)
        for start, end in intervals:
            known |= (feat.t >= start - .03) & (feat.t <= end + .03)
        for edge_index, edge in enumerate(("onset", "offset")):
            values = probability[:, edge_index].copy()
            values[~known] = 0.
            peaks = boundary_probability_peaks(feat.t, values, threshold=.5, minimum_distance_seconds=.04)
            metric = boundary_event_metrics(peaks, [span[edge_index] for span in intervals], .03)
            group["boundary"][edge].update({key: metric[key] for key in (
                "true_positive", "false_positive", "false_negative",
            )})


def summarize_group(group):
    boundary = {edge: boundary_metrics_from_counts(
        counter["true_positive"], counter["false_positive"], counter["false_negative"], .03,
    ) for edge, counter in group["boundary"].items()}
    return {"mapping": error_summary(group["errors"]),
            "rejection": {"points": group["reject_points"],
                          "rate": group["rejected"] / group["reject_points"] if group["reject_points"] else None},
            "boundary": {**boundary, "combined": combined_boundary_metrics(boundary)}}


@torch.no_grad()
def evaluate(runtime, cases, heads, guidance):
    """Both heads share exactly the same frozen alignment evidence and references."""
    from .robust_model import Encoded
    systems = ("identity", "aafa", *SOURCES)
    grouped = {name: defaultdict(blank_group) for name in systems}
    by_song = {name: defaultdict(blank_group) for name in systems}
    for case in tqdm(cases, desc="Paired context evaluation", ascii=True, mininterval=1.):
        features = pair_features(runtime, case)
        fa, fb = features
        inputs = head_inputs(runtime.model, fa, fb)
        probabilities = {source: [head(frames).sigmoid().cpu().numpy() for frames in inputs[source]]
                         for source, head in heads.items()}
        # Same un-guided decoder path as production, including active-audio trimming.
        evidence, _, _ = runtime.model(fa, fb, None)
        evidence = evidence.cpu().numpy()
        ia = np.flatnonzero((fa.t >= fa.active[0]) & (fa.t < fa.active[1]))
        ib = np.flatnonzero((fb.t >= fb.active[0]) & (fb.t < fb.active[1]))
        if not len(ia) or not len(ib):
            baseline = runtime.align(Encoded(fa), Encoded(fb))
            axes = {name: baseline for name in ("aafa", *SOURCES)}
        else:
            z = evidence[np.ix_(ia, ib)]
            axes = {"aafa": decode(z, fa.t[ia], fb.t[ib])}
            for source in SOURCES:
                prior = boundary_pair_prior(*probabilities[source], guidance)
                axes[source] = decode(z, fa.t[ia], fb.t[ib], boundary_prior=prior[np.ix_(ia, ib)])
        key = case["cohort"] + "/" + case["variant"]
        song_key = key + "/" + case["song_key"]
        for name in systems:
            for group in (grouped[name][key], by_song[name][song_key]):
                add_mapping(group, case, axes.get(name))
                if name in heads:
                    add_boundaries(group, case, features, probabilities[name])
    report = {"protocol": VERSION, "pairs": len(cases), "boundary_threshold": .5,
              "tolerance_ms": 30., "guidance_weight": guidance,
              "boundary_scope": "per ordered pair, side, edge; shared known regions; not standalone F1",
              "errors": "NaN rejections count as misses; median/P90 use accepted anchors only",
              "systems": {name: {key: summarize_group(value) for key, value in groups.items()}
                          for name, groups in grouped.items()},
              "by_song": {name: {key: summarize_group(value) for key, value in groups.items()}
                          for name, groups in by_song.items()}}
    return report


def boundary_score(report, source):
    counts = Counter()
    for result in report["systems"][source].values():
        metric = result["boundary"]["combined"]
        counts.update({key: metric[key] for key in ("true_positive", "false_positive", "false_negative")})
    return boundary_metrics_from_counts(counts["true_positive"], counts["false_positive"],
                                        counts["false_negative"], .03)["f1"]


def export_model(model, head, source):
    previous = model.phone_boundary_head, model.phone_boundary_source
    model.phone_boundary_head, model.phone_boundary_source = head, source
    model.phone_boundary_target_version = BOUNDARY_TARGET_VERSION
    state = deepcopy(model.state())
    model.phone_boundary_head, model.phone_boundary_source = previous
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=1024)
    parser.add_argument("--dev-pairs", type=int, default=76)
    parser.add_argument("--test-pairs", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--guidance-weight", type=float, default=.25)
    parser.add_argument("--seed", type=int, default=2711)
    parser.add_argument("--save-every", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if (min(args.train_pairs, args.dev_pairs, args.test_pairs, args.epochs, args.save_every) < 1
            or not np.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not 0 <= args.guidance_weight <= 2):
        parser.error("Counts, learning rate and guidance settings must be valid")
    torch.set_num_threads(2)
    args.run_dir = args.run_dir.resolve()
    if not args.resume and args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {args.run_dir}")
    initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    if args.resume:
        manifest = json.loads((args.run_dir / "data/manifest.json").read_text(encoding="utf-8"))
        cases, provenance = manifest["cases"], manifest["provenance"]
    else:
        cases, provenance = prepare(args, initial)
    config = {"version": VERSION, "initializer_sha256": sha256(args.init_checkpoint),
              "manifest_sha256": sha256(args.run_dir / "data/manifest.json"),
              "learning_rate": args.learning_rate, "guidance_weight": args.guidance_weight,
              "seed": args.seed, "train_pairs": args.train_pairs, "dev_pairs": args.dev_pairs,
              "test_pairs": args.test_pairs,
              "target_version": BOUNDARY_TARGET_VERSION,
              "head_initialization": "identical random conv3 weights for both sources",
              "checkpoint_selection": "development paired boundary micro F1; mapping is reported separately"}
    model = EditModel(args.device)
    model.restore(initial.get("model", initial))
    model.requires_grad_(False).eval()
    frozen_before = {name: value.detach().cpu().clone() for name, value in model.named_parameters()}
    runtime = Runtime(args.device, model, acceleration="torch", teacher_cache=True)
    heads = initialize_heads(model, args.seed)
    optimizers = {source: torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=.01)
                  for source, head in heads.items()}
    epoch = cursor = step = 0
    best = {source: -1. for source in SOURCES}
    if args.resume:
        saved = torch.load(args.run_dir / "last.pt", map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Context experiment schedule or data differ from checkpoint")
        for source in SOURCES:
            heads[source].load_state_dict(saved["heads"][source])
            optimizers[source].load_state_dict(saved["optimizers"][source])
        epoch, cursor, step, best = saved["epoch"], saved["cursor"], saved["step"], saved["best"]
        if args.epochs < epoch:
            raise ValueError("Epoch target precedes saved completed epochs")
    dump(args.run_dir / "config.json", {**config, "epochs": args.epochs, "provenance": provenance})

    def save(completed, next_cursor):
        checkpoint(args.run_dir / "last.pt", {
            "config": config, "epoch": completed, "cursor": next_cursor, "step": step, "best": best,
            "heads": {source: head.state_dict() for source, head in heads.items()},
            "optimizers": {source: optimizer.state_dict() for source, optimizer in optimizers.items()},
        })

    for current_epoch in range(epoch, args.epochs):
        order = list(range(len(cases["train"])))
        random.Random(f"context:{args.seed}:{current_epoch}").shuffle(order)
        if not 0 <= cursor <= len(order):
            raise ValueError("Invalid paired experiment cursor")
        for position in tqdm(range(cursor, len(order)), initial=cursor, total=len(order),
                             desc=f"Both heads {current_epoch+1}/{args.epochs}", ascii=True):
            train_pair(runtime, cases["train"][order[position]], heads, optimizers)
            step += 1
            if step % args.save_every == 0:
                save(current_epoch, position+1)
        report = evaluate(runtime, cases["dev"], heads, args.guidance_weight)
        report.update(epoch=current_epoch+1, optimizer_steps_per_head=step)
        dump(args.run_dir / f"valid-{current_epoch+1:02}.json", report)
        for source in SOURCES:
            score = boundary_score(report, source)
            if score > best[source]:
                best[source] = score
                checkpoint(args.run_dir / f"best_{source}.pt", {
                    **export_model(model, heads[source], source), "epoch": current_epoch+1,
                    "paired_boundary_f1": score, "config": config,
                })
            print(f"Epoch {current_epoch+1}: {source} paired boundary F1={score:.4f}", flush=True)
        cursor = 0
        save(current_epoch+1, 0)
    for source in SOURCES:
        saved = torch.load(args.run_dir / f"best_{source}.pt", map_location="cpu", weights_only=True)
        heads[source].load_state_dict(saved["phone_boundaries"]["state_dict"])
    for split in ("test", "real"):
        report = evaluate(runtime, cases[split], heads, args.guidance_weight)
        report["provenance"] = provenance
        dump(args.run_dir / f"{split}.json", report)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.detach().cpu(), frozen_before[name], rtol=0, atol=0)
    dump(args.run_dir / "complete.json", {
        "completed_epochs": args.epochs, "optimizer_steps_per_head": step,
        "best_development_boundary_f1": best, "frozen_parameters_bitwise_unchanged": True,
        "evaluation": ["test.json", "real.json"],
    })
    print("Completed both heads and held-out evaluation; frozen weights unchanged.", flush=True)


if __name__ == "__main__":
    main()
