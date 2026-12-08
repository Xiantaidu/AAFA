"""Fine-tune AAFA from paired performances of the same lyrics."""

from __future__ import annotations

import argparse
import copy
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import hashlib
import io
from pathlib import Path
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from .augmentation import student_augment
from .synthetic_data import BASE, POOL, SEED, schedule
from .paired_train import checkpoint
from .dataset import OUT, ROOT, dump, records
from .features import SR, read
from .muon_optimizer import MuonWithAdamW
from .replay import edit_schedule, prepare_example
from .robust_model import EditModel, Runtime, training_loss
from .boundary_training import (
    boundary_training_examples,
    boundary_training_step,
    combined_boundary_metrics,
    freeze_for_boundary_training,
)
from .phone_types import BOUNDARY_TARGET_VERSION, LEGACY_BOUNDARY_TARGET_VERSION
from .voiced_benchmark import benchmark, japanese
from .window_training import (
    add_hard_negative_context,
    crop_pair_window,
    warp_student_timeline,
)

VERSION = "real-pair-window-finetune-v2"
PAIR_DATA = ROOT / "dataset" / "pairs"
DEFAULT_MINIMUM_HIT50 = 0.90
PAUSE_PHONES = {"SP", "AP"}
MUON_PARAMETER_NAMES = {
    "base.proj.1.weight",
    "base.backbone.audio_input_proj.1.weight",
}
WINDOW_SECONDS = 10.0
WINDOW_STEP_SECONDS = 8.0


def _feature_path(value):
    path = Path(value)
    return path if path.is_absolute() else BASE / path


def _resolve_manifest_paths(rows, root):
    """Use package-relative paths, preserving existing legacy file locations."""
    root = Path(root).resolve()
    for row in rows:
        for key in ("a_path", "b_path", "a_feature_path", "b_feature_path"):
            value = row.get(key)
            if not isinstance(value, (str, Path)) or not value:
                continue
            path = Path(value)
            if not path.is_absolute():
                candidate = root / path
                legacy = BASE / path
                row[key] = str((legacy if not candidate.exists() and legacy.exists()
                                else candidate).resolve())
        for side, key in (("a", "teacher_textgrid_path"), ("b", "student_textgrid_path")):
            value = row.get(key)
            if not isinstance(value, (str, Path)) or not value:
                continue
            path = Path(value)
            if path.is_absolute():
                continue
            candidate = root / path
            audio = row.get(side + "_feature_path")
            if not candidate.exists() and audio:
                audio = Path(audio)
                if len(audio.parents) > 2:
                    legacy = audio.parents[2] / path
                    if legacy.exists():
                        candidate = legacy
            row[key] = str(candidate.resolve())


def annotation_reference(rows):
    sources = {
        str(row.get(key, "")).lower()
        for row in rows
        for key in ("annotation_source", "annotation_version", "teacher", "boundary_source")
    }
    if any("tifa" in source for source in sources):
        return "TIFA teacher agreement; not human timing ground truth"
    return "supplied phone timings; not human timing ground truth"


def load_annotation_provenance(data):
    import json

    summary_path = Path(data) / "summary.json"
    if not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    provenance = summary.get("annotation_provenance")
    if provenance is None:
        return None
    for split, expected in summary.get("manifest_sha256", {}).items():
        if split not in ("train", "valid", "test"):
            raise ValueError(f"Unexpected provenance split: {split}")
        with (Path(data) / (split + ".jsonl")).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Annotation provenance manifest hash mismatch: {split}")
    return {**provenance, "dataset_summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest()}


def checkpoint_selection_score(hit50, coverage, minimum_hit50=DEFAULT_MINIMUM_HIT50):
    """Prefer coverage while enforcing a floor on song-macro hit@50 ms.

    If no checkpoint reaches the floor, retain the one with the highest hit@50
    as a clearly ineligible fallback instead of claiming a coverage improvement.
    """
    hit50 = float(hit50)
    coverage = float(coverage)
    eligible = hit50 >= float(minimum_hit50)
    if eligible:
        score = (1, coverage, hit50)
    else:
        score = (0, hit50, coverage)
    return score, eligible


def save_best_boundary(run_dir, model, report, initializer, best_boundary):
    """Track fixed-threshold boundary F1 independently of alignment selection."""
    metrics = report.get("phone_boundary_validation")
    if metrics is None:
        return best_boundary
    combined = combined_boundary_metrics(metrics)
    metrics["combined"] = combined
    eligible = combined["reference_events"] > 0
    score = combined["f1"]
    report["boundary_checkpoint_selection"] = {
        "metric": "onset_offset_micro_f1", "score": score,
        "tolerance_ms": combined["tolerance_ms"], "threshold": metrics["threshold"],
        "eligible": eligible,
    }
    if eligible and (best_boundary is None or score > best_boundary):
        checkpoint(run_dir / "best_boundary.pt", {
            **model.state(), "epoch": report["epoch"], "step": report["step"],
            "phone_boundary_validation": metrics,
            "boundary_checkpoint_selection": report["boundary_checkpoint_selection"],
            "initializer": initializer,
        })
        return score
    return best_boundary


def _phone_signature(row):
    return tuple(
        phone
        for phone, *_ in row.get("phones_samples", ())
        if phone not in PAUSE_PHONES
    )


def _split_muon_parameters(named_parameters):
    muon_parameters = []
    adamw_parameters = []
    for name, parameter in named_parameters:
        if not parameter.requires_grad:
            continue
        if name in MUON_PARAMETER_NAMES:
            if parameter.ndim != 2:
                raise ValueError(f"Muon projection must be a matrix: {name}")
            muon_parameters.append(parameter)
        else:
            adamw_parameters.append(parameter)
    if len(muon_parameters) != len(MUON_PARAMETER_NAMES):
        raise ValueError("Expected both trainable ContentVec projection matrices for Muon")
    return muon_parameters, adamw_parameters


def resume_config_matches(saved_config, current_config):
    saved = dict(saved_config)
    current = dict(current_config)
    # Older mixed-dataset runs stored an unused external-tool path even though
    # they selected checkpoints with the same paired-clip validator. Migrate only
    # that known protocol; old full-song worker runs must start a new run.
    legacy_paired_validation = (
        saved.get("validation_protocol") is None
        and saved.get("copyvocal_sliding_worker_sha256") is None
        and saved.get("validation_data") == saved.get("training_data")
    )
    if legacy_paired_validation and current.get("validation_protocol") == "aafa_paired_clips_v1":
        saved.pop("copyvocal_root", None)
        saved.pop("copyvocal_sliding_worker_sha256", None)
        current.pop("validation_protocol", None)
    # Epochs is the total target, so it may increase when extending a run.
    for key in ("epochs", "window_training_sha256"):
        saved.pop(key, None)
        current.pop(key, None)
    # Adding a new boundary head is a safe one-way resume upgrade: its weights
    # start fresh while the existing alignment and phone-type state is kept.
    if "phone_boundary_supervision" not in saved:
        current.pop("phone_boundary_supervision", None)
    for config in (saved, current):
        if "phone_boundary_supervision" in config:
            boundary = dict(config["phone_boundary_supervision"])
            boundary.setdefault("architecture", "conv3")
            boundary.setdefault("source", "projection")
            boundary.setdefault("target_version", LEGACY_BOUNDARY_TARGET_VERSION)
            config["phone_boundary_supervision"] = boundary
    return saved == current


def optimizer_state_with_added_parameters(saved_state, optimizer, parameter_count):
    """Extend a saved AdamW group so a newly introduced head starts with empty state."""
    if parameter_count <= 0:
        return saved_state
    migrated = copy.deepcopy(saved_state)
    if isinstance(optimizer, MuonWithAdamW):
        saved_inner = migrated["adamw"]
        current_groups = optimizer.adamw.param_groups
    else:
        saved_inner = migrated
        current_groups = optimizer.param_groups
    saved_groups = saved_inner["param_groups"]
    if len(saved_groups) != len(current_groups):
        raise ValueError("Cannot migrate optimizer with a different number of parameter groups")
    differences = [
        len(current["params"]) - len(saved["params"])
        for saved, current in zip(saved_groups, current_groups)
    ]
    if any(value < 0 for value in differences) or sum(differences) != parameter_count:
        raise ValueError("Saved optimizer parameters do not match the boundary-head upgrade")
    if sum(value > 0 for value in differences) != 1:
        raise ValueError("Boundary-head optimizer migration expected one expanded group")
    all_ids = [
        int(identifier)
        for group in saved_groups
        for identifier in group["params"]
    ]
    next_identifier = max(all_ids, default=-1) + 1
    for saved, difference in zip(saved_groups, differences):
        if difference:
            saved["params"].extend(range(next_identifier, next_identifier + difference))
            next_identifier += difference
    return migrated


def hard_negative_index(rows):
    indexed = defaultdict(list)
    seen = set()
    for row in rows:
        if row.get("partial_song_window"):
            # Two independently cropped windows can share the same sung phrase.
            continue
        segment_key = row["a_id"].split("#", 1)[-1]
        signature = _phone_signature(row)
        for side in ("a", "b"):
            singer = row.get(f"{side}_singer")
            if singer is None:
                continue
            path = row[side + "_path"]
            key = (row["song_key"], singer, segment_key, path)
            if key in seen:
                continue
            seen.add(key)
            indexed[row["song_key"], singer].append(
                (segment_key, path, signature, row["id"])
            )
    return indexed


def select_hard_negative(row, singer, index, rng):
    if singer is None:
        return None
    segment_key = row["a_id"].split("#", 1)[-1]
    target = _phone_signature(row)
    candidates = [
        candidate
        for candidate in index.get((row["song_key"], singer), ())
        if candidate[0] != segment_key and candidate[3] != row["id"]
        and candidate[2] != target
    ]
    if not candidates:
        return None
    ranked = sorted(
        candidates,
        key=lambda candidate: SequenceMatcher(
            None, target, candidate[2], autojunk=False
        ).ratio(),
        reverse=True,
    )
    top = ranked[: min(5, len(ranked))]
    return top[int(rng.integers(len(top)))][1]


def prepare_real_pair(row, epoch, seed, negative_index=None, *, phone_type_language=None):
    digest = hashlib.sha256(f"{VERSION}:{seed}:{epoch}:{row['id']}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    swapped = bool(rng.integers(2))
    teacher_side, student_side = ("b", "a") if swapped else ("a", "b")
    student_wave = read(row[student_side + "_path"])

    phones = row.get("augmentation_phones", row["phones_samples"])
    phone_samples = row["phones_samples"]
    segments = row["segments_samples"]
    if swapped:
        phones = [[phone, b0, b1, a0, a1] for phone, a0, a1, b0, b1 in phones]
        phone_samples = [
            [phone, b0, b1, a0, a1] for phone, a0, a1, b0, b1 in phone_samples
        ]
        segments = [
            [kind, b0, b1, a0, a1, index] for kind, a0, a1, b0, b1, index in segments
        ]

    if phone_type_language is not None:
        from .phone_types import (
            phone_boundary_indices,
            segment_phone_types,
            transformed_phone_intervals,
        )

        phone_types = segment_phone_types(phone_samples, segments, phone_type_language)
        boundary_indices = phone_boundary_indices(
            phone_samples, segments, phone_type_language
        )

    student_wave, augmentation = student_augment(
        student_wave, SR, phones, rng, pure_gap=False, enabled=True
    )
    student_wave, segments, timing_augmentation = (
        warp_student_timeline(
            student_wave, phone_samples, phones, segments, rng, SR
        )
    )
    warped_segments = segments
    teacher_frames = round(row[teacher_side + "_duration_s"] * SR)
    student_wave, segments, teacher_crop, student_crop, window_augmentation = (
        crop_pair_window(
            student_wave,
            segments,
            rng,
            SR,
            teacher_frames,
            **({"probability": 0.0} if row.get("partial_song_window") else {}),
        )
    )
    student_singer = row.get(student_side + "_singer")
    negative_path = select_hard_negative(
        row, student_singer, negative_index or {}, rng
    )
    negative_wave = (
        read(negative_path)
        if negative_path and rng.random() < 0.35
        else None
    )
    cropped_student_length = len(student_wave)
    student_wave, segments, negative_augmentation = add_hard_negative_context(
        student_wave, segments, negative_wave, rng, SR
    )

    augmented = (
        augmentation != ("clean",)
        or timing_augmentation != ("clean_timing",)
        or window_augmentation != ("full_window",)
        or negative_augmentation != ("no_hard_negative",)
    )
    use_cached_student = not augmented
    label = {"sample_rate": SR, "segments_samples": segments}
    if phone_type_language is not None:
        from .phone_types import phone_boundary_intervals_from_segments

        label["phone_type_intervals_samples"] = transformed_phone_intervals(segments, phone_types)
        teacher_bounds = (tuple(round(t * SR) for t in teacher_crop)
                          if teacher_crop is not None else (0, teacher_frames))
        prefix = (len(student_wave) - cropped_student_length
                  if "hard_negative_prefix" in negative_augmentation else 0)
        label["phone_boundary_intervals_samples"] = phone_boundary_intervals_from_segments(
            warped_segments, boundary_indices, teacher_crop=teacher_bounds,
            student_crop=student_crop or (0, cropped_student_length), student_prefix=prefix,
        )
    return {
        "teacher_feature_path": row[teacher_side + "_feature_path"],
        "student_feature_path": row[student_side + "_feature_path"],
        "teacher_crop": teacher_crop,
        "student_crop": (
            None
            if student_crop is None
            else (student_crop[0] / SR, student_crop[1] / SR)
        ),
        "student_wave": None if use_cached_student else student_wave,
        "label": label,
        "augmentation": tuple(
            tag
            for group in (
                augmentation,
                timing_augmentation,
                window_augmentation,
                negative_augmentation,
            )
            for tag in group
        ),
        "swapped": swapped,
    }


def ordered_real_pairs(
    rows, epoch, seed, workers, negative_index=None, *, start=0,
    phone_type_language=None,
):
    if not 0 <= workers <= 6 or not 0 <= start <= len(rows):
        raise ValueError("workers must be 0..6 and start must be a valid cursor")

    def prepare(row):
        return prepare_real_pair(
            row, epoch, seed, negative_index,
            phone_type_language=phone_type_language,
        )

    if workers == 0:
        for row in rows[start:]:
            yield row, prepare(row)
        return

    # Load librosa before worker threads can first import it concurrently.
    from librosa.effects import pitch_shift  # noqa: F401

    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="real-pair")
    pending = deque()
    next_index = start

    def submit_one():
        nonlocal next_index
        if next_index < len(rows):
            row = rows[next_index]
            next_index += 1
            pending.append((row, executor.submit(prepare, row)))

    try:
        for _ in range(workers * 2):
            submit_one()
        while pending:
            row, future = pending.popleft()
            prepared = future.result()
            submit_one()
            yield row, prepared
    finally:
        for _, future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


def encode_real_pair(runtime, prepared):
    teacher_ref = {"path": _feature_path(prepared["teacher_feature_path"])}
    if prepared["teacher_crop"] is not None:
        teacher_ref["crop"] = prepared["teacher_crop"]
    teacher = runtime.teacher(teacher_ref)
    if prepared["student_wave"] is None:
        student_ref = {"path": _feature_path(prepared["student_feature_path"])}
        if prepared["student_crop"] is not None:
            student_ref["crop"] = prepared["student_crop"]
        student = runtime.teacher(student_ref)
    else:
        student = runtime.encode(prepared["student_wave"], True).cvec
    return teacher, student


def _phone_boundary_anchors(phones_samples):
    anchors = []
    for phone, a0, a1, b0, b1 in phones_samples:
        if phone in PAUSE_PHONES:
            continue
        margin = min(round(0.03 * SR), (a1 - a0) // 4, (b1 - b0) // 4)
        if margin >= 1:
            anchors.extend(((a0 + margin, b0 + margin), (a1 - margin, b1 - margin)))
    return anchors


def validate(runtime, rows):
    per_song = {}
    for row in tqdm(
        rows,
        desc="Paired validation",
        unit="pair",
        ascii=True,
        dynamic_ncols=True,
        mininterval=0.6,
    ):
        teacher = runtime.teacher({"path": _feature_path(row["a_feature_path"])})
        student = runtime.teacher({"path": _feature_path(row["b_feature_path"])})
        from .robust_model import Encoded

        axis_a, axis_b = runtime.align(Encoded(teacher), Encoded(student))

        anchors = _phone_boundary_anchors(row["phones_samples"])
        if not anchors:
            continue
        anchor_array = np.asarray(anchors, dtype=np.float64) / SR
        predicted_a, _ = axis_a.query(anchor_array[:, 0])
        predicted_b, _ = axis_b.query(anchor_array[:, 1])
        errors_a = np.abs(predicted_a - anchor_array[:, 1]) * 1000
        errors_b = np.abs(predicted_b - anchor_array[:, 0]) * 1000
        song = per_song.setdefault(row["song_key"], {"a_to_b": [], "b_to_a": []})
        song["a_to_b"].extend(errors_a.tolist())
        song["b_to_a"].extend(errors_b.tolist())

    summary = {}
    if not per_song:
        raise ValueError("Validation produced no usable phone anchors")
    for key, value in per_song.items():
        summary[key] = {}
        for direction in ("a_to_b", "b_to_a"):
            errors = np.asarray(value[direction], dtype=np.float64)
            finite = np.isfinite(errors)
            summary[key][direction] = {
                "anchors": len(errors),
                "hit50": float(np.mean(finite & (errors <= 50))),
                "coverage": float(np.mean(finite)),
                "mae_ms": float(np.mean(errors[finite])) if finite.any() else None,
            }
    forward = [value["a_to_b"] for value in summary.values()]
    reverse = [value["b_to_a"] for value in summary.values()]
    a_to_b_mae = [v["mae_ms"] for v in forward if v["mae_ms"] is not None]
    return {
        "pairs": len(rows),
        "songs": len(summary),
        "song_macro_a_to_b_hit50": float(np.mean([v["hit50"] for v in forward])),
        "song_macro_a_to_b_coverage": float(np.mean([v["coverage"] for v in forward])),
        "song_macro_a_to_b_mae_ms": float(np.mean(a_to_b_mae)) if a_to_b_mae else None,
        "song_macro_b_to_a_hit50": float(np.mean([v["hit50"] for v in reverse])),
        "by_song": summary,
    }


@torch.no_grad()
def validate_phone_types(
    runtime, rows, language, *, window_seconds=WINDOW_SECONDS,
    window_step_seconds=WINDOW_STEP_SECONDS,
):
    """Measure phone types on deduplicated, bounded crops of held-out recordings."""
    from .phone_types import (
        CLASSES,
        confusion_report,
        frame_targets,
        textgrid_intervals,
    )

    if runtime.model is None or runtime.model.phone_type_head is None:
        raise ValueError("Phone-type validation requires a trained auxiliary head")
    if (
        not np.isfinite(window_seconds)
        or not np.isfinite(window_step_seconds)
        or window_seconds <= 0
        or window_step_seconds <= 0
        or window_step_seconds > window_seconds
        or window_seconds > 40.0
    ):
        raise ValueError(
            "Phone-type validation windows must be positive, step <= window, and <= 40 seconds"
        )
    recordings = {}
    for row in rows:
        for side, textgrid_key, duration_key in (
            ("a", "teacher_textgrid_path", "a_duration_s"),
            ("b", "student_textgrid_path", "b_duration_s"),
        ):
            audio_path = _feature_path(row[side + "_feature_path"]).resolve()
            textgrid_path = Path(row[textgrid_key])
            if not textgrid_path.is_absolute():
                textgrid_path = (
                    textgrid_path if textgrid_path.exists()
                    else audio_path.parents[2] / textgrid_path
                    if len(audio_path.parents) > 2
                    else audio_path.parent / textgrid_path
                )
            textgrid_path = textgrid_path.resolve()
            key = (audio_path, textgrid_path)
            duration = float(row[duration_key])
            previous = recordings.get(key)
            if previous is not None and abs(previous["duration"] - duration) > 0.01:
                raise ValueError(f"Inconsistent held-out duration for {audio_path}")
            recordings.setdefault(
                key,
                {"audio": audio_path, "textgrid": textgrid_path, "duration": duration},
            )

    truths = {"teacher": [], "student": []}
    predictions = {"teacher": [], "student": []}
    ignored_labels = set()
    chunk_seconds = float(window_seconds)
    chunk_step_seconds = float(window_step_seconds)
    chunks_processed = 0
    for recording in recordings.values():
        intervals, ignored = textgrid_intervals(recording["textgrid"], language)
        ignored_labels.update(ignored)
        duration = recording["duration"]
        chunk_starts = [0.0]
        while chunk_starts[-1] + chunk_seconds < duration:
            chunk_starts.append(chunk_starts[-1] + chunk_step_seconds)
        for chunk_index, chunk_start in enumerate(chunk_starts):
            chunk_end = min(duration, float(chunk_start) + chunk_seconds)
            core_start = (
                0.0
                if chunk_index == 0
                else 0.5 * (chunk_starts[chunk_index - 1] + chunk_start + chunk_seconds)
            )
            core_end = (
                duration
                if chunk_index + 1 == len(chunk_starts)
                else 0.5 * (chunk_start + chunk_seconds + chunk_starts[chunk_index + 1])
            )
            features = runtime.teacher({
                "path": recording["audio"],
                "crop": (float(chunk_start), chunk_end),
            })
            local_intervals = [
                [
                    category,
                    max(start, chunk_start) - chunk_start,
                    min(end, chunk_end) - chunk_start,
                ]
                for category, start, end in intervals
                if start < chunk_end and end > chunk_start
            ]
            targets = frame_targets(features.t, local_intervals, sample_rate=1.0)
            absolute_times = features.t + chunk_start
            owned = (absolute_times >= core_start) & (absolute_times < core_end)
            valid = (targets != -100) & owned
            if not valid.any():
                continue
            for role in ("teacher", "student"):
                logits = runtime.model.phone_type_logits(features, role)
                probabilities = logits.softmax(-1).cpu().numpy()
                truths[role].append(targets[valid])
                predictions[role].append(probabilities[valid])
            chunks_processed += 1

    combined_truth = [*truths["teacher"], *truths["student"]]
    combined_predictions = [*predictions["teacher"], *predictions["student"]]
    if not combined_truth:
        return {
            "classes": list(CLASSES), "labelled_frames": 0,
            "balanced_accuracy": None,
            "reference": "held-out phones tiers from the validation manifest",
            "recordings": len(recordings), "chunks_processed": chunks_processed,
        }
    result = confusion_report(
        np.concatenate(combined_predictions), np.concatenate(combined_truth)
    )
    result["by_head"] = {
        role: confusion_report(np.concatenate(predictions[role]), np.concatenate(truths[role]))
        if truths[role]
        else None
        for role in ("teacher", "student")
    }
    result["reference"] = annotation_reference(rows)
    result["language_inventory"] = language
    result["recordings"] = len(recordings)
    result["chunks_processed"] = chunks_processed
    result["chunk_seconds"] = chunk_seconds
    result["chunk_step_seconds"] = chunk_step_seconds
    result["chunk_overlap_seconds"] = chunk_seconds - chunk_step_seconds
    result["overlap_aggregation"] = "midpoint ownership; each frame counted once"
    result["ignored_textgrid_labels"] = sorted(ignored_labels)
    return result


@torch.no_grad()
def validate_phone_boundaries(
    runtime, rows, language, *, window_seconds=WINDOW_SECONDS,
    window_step_seconds=WINDOW_STEP_SECONDS, threshold=0.5,
    tolerance_seconds=0.03, minimum_distance_seconds=0.04, thresholds=None,
):
    """Score phone onset/offset events on deduplicated sliding dev audio."""
    from .phone_types import (
        boundary_event_metrics,
        boundary_metrics_from_counts,
        boundary_probability_peaks,
        deduplicate_boundary_events,
        textgrid_phone_boundaries,
    )

    if runtime.model is None or runtime.model.phone_boundary_head is None:
        raise ValueError("Phone-boundary validation requires a trained boundary head")
    if getattr(runtime.model, "phone_boundary_source", "projection") != "projection":
        raise ValueError("Backbone boundaries require paired evaluation via train_boundary_context.py")
    settings = sorted({float(threshold), *(float(value) for value in
                                          ([] if thresholds is None else thresholds))})
    if (
        not np.isfinite(window_seconds)
        or not np.isfinite(window_step_seconds)
        or window_seconds <= 0
        or window_step_seconds <= 0
        or window_step_seconds > window_seconds
        or window_seconds > 40.0
        or any(not 0.0 < value < 1.0 for value in settings)
        or not np.isfinite(tolerance_seconds)
        or tolerance_seconds <= 0
        or not np.isfinite(minimum_distance_seconds)
        or minimum_distance_seconds <= 0
    ):
        raise ValueError("Invalid phone-boundary validation windows or event settings")

    recordings = {}
    for row in rows:
        for side, textgrid_key, duration_key in (
            ("a", "teacher_textgrid_path", "a_duration_s"),
            ("b", "student_textgrid_path", "b_duration_s"),
        ):
            audio_path = _feature_path(row[side + "_feature_path"]).resolve()
            textgrid_path = Path(row[textgrid_key])
            if not textgrid_path.is_absolute():
                textgrid_path = (
                    textgrid_path if textgrid_path.exists()
                    else audio_path.parents[2] / textgrid_path
                    if len(audio_path.parents) > 2
                    else audio_path.parent / textgrid_path
                )
            textgrid_path = textgrid_path.resolve()
            key = (audio_path, textgrid_path)
            duration = float(row[duration_key])
            previous = recordings.get(key)
            if previous is not None and abs(previous["duration"] - duration) > 0.01:
                raise ValueError(f"Inconsistent held-out duration for {audio_path}")
            recordings.setdefault(
                key,
                {"audio": audio_path, "textgrid": textgrid_path, "duration": duration},
            )

    counts = {value: {role: {"onset": Counter(), "offset": Counter()}
                      for role in ("teacher", "student")} for value in settings}
    ignored_labels = set()
    chunks_processed = 0
    chunk_seconds = float(window_seconds)
    chunk_step_seconds = float(window_step_seconds)

    for recording in recordings.values():
        intervals, ignored = textgrid_phone_boundaries(recording["textgrid"], language)
        ignored_labels.update(ignored)
        duration = recording["duration"]
        clipped = [
            (max(0.0, float(start)), min(duration, float(end)))
            for start, end in intervals
            if float(end) > 0.0 and float(start) < duration
        ]
        recording_predictions = {
            value: {role: {"onset": [], "offset": []} for role in ("teacher", "student")}
            for value in settings
        }
        references = {
            "onset": [start for start, end in clipped if end > start],
            "offset": [end for start, end in clipped if end > start],
        }

        chunk_starts = [0.0]
        while chunk_starts[-1] + chunk_seconds < duration:
            chunk_starts.append(chunk_starts[-1] + chunk_step_seconds)
        for chunk_index, chunk_start in enumerate(chunk_starts):
            chunk_end = min(duration, float(chunk_start) + chunk_seconds)
            core_start = (
                0.0
                if chunk_index == 0
                else 0.5 * (chunk_starts[chunk_index - 1] + chunk_start + chunk_seconds)
            )
            core_end = (
                duration
                if chunk_index + 1 == len(chunk_starts)
                else 0.5 * (chunk_start + chunk_seconds + chunk_starts[chunk_index + 1])
            )
            features = runtime.teacher({
                "path": recording["audio"],
                "crop": (float(chunk_start), chunk_end),
            })
            absolute_times = np.asarray(features.t, dtype=np.float64) + chunk_start
            known = np.zeros(len(absolute_times), dtype=bool)
            for start, end in clipped:
                known |= (
                    (absolute_times >= start - tolerance_seconds)
                    & (absolute_times <= end + tolerance_seconds)
                )
            owned = (absolute_times >= core_start) & (absolute_times < core_end)
            if not np.any(known & owned):
                continue

            for role in ("teacher", "student"):
                probabilities = runtime.model.phone_boundary_logits(features, role).sigmoid().cpu().numpy()
                for edge_index, edge_name in enumerate(("onset", "offset")):
                    allowed_probabilities = probabilities[:, edge_index].copy()
                    allowed_probabilities[~known] = 0.0
                    for value in settings:
                        peaks = boundary_probability_peaks(
                            features.t,
                            allowed_probabilities,
                            threshold=value,
                            minimum_distance_seconds=minimum_distance_seconds,
                        )
                        recording_predictions[value][role][edge_name].extend(
                            float(event + chunk_start)
                            for event in peaks
                            if core_start <= event + chunk_start < core_end
                        )
            chunks_processed += 1
        for value in settings:
            for role in ("teacher", "student"):
                for edge in ("onset", "offset"):
                    events = deduplicate_boundary_events(
                        recording_predictions[value][role][edge], minimum_distance_seconds
                    )
                    metrics = boundary_event_metrics(events, references[edge], tolerance_seconds)
                    for key in ("true_positive", "false_positive", "false_negative"):
                        counts[value][role][edge][key] += metrics[key]

    def summarize(counter):
        return boundary_metrics_from_counts(
            counter["true_positive"], counter["false_positive"], counter["false_negative"],
            tolerance_seconds,
        )

    def summary(value):
        counters = counts[value]
        by_head = {role: {edge: summarize(c) for edge, c in edges.items()}
                   for role, edges in counters.items()}
        result = {edge: summarize(counters["teacher"][edge] + counters["student"][edge])
                  for edge in ("onset", "offset")}
        return {**result, "combined": combined_boundary_metrics(result), "by_head": by_head,
                "threshold": value}

    return {
        **summary(threshold),
        **({"threshold_sweep": [summary(value) for value in settings]}
           if thresholds is not None else {}),
        "event_matching": "per-recording and per-role, micro-averaged counts",
        "reference": annotation_reference(rows),
        "recordings": len(recordings),
        "chunks_processed": chunks_processed,
        "chunk_seconds": chunk_seconds,
        "chunk_step_seconds": chunk_step_seconds,
        "chunk_overlap_seconds": chunk_seconds - chunk_step_seconds,
        "overlap_aggregation": (
            "midpoint ownership plus per-recording cross-window event deduplication"
        ),
        "threshold": threshold,
        "minimum_distance_ms": minimum_distance_seconds * 1000.0,
        "ignored_textgrid_labels": sorted(ignored_labels),
    }

def make_synthetic_replay(epoch, seed, count):
    rows = schedule(list(records(BASE / POOL)), epoch, seed)
    planned = edit_schedule(rows, seed, epoch)
    indices = np.linspace(0, len(rows) - 1, count, dtype=int)
    return [(rows[i], planned) for i in indices]


def select_real_pairs(rows, limit):
    rows = sorted(
        rows, key=lambda row: hashlib.sha256(f"{VERSION}:{row['id']}".encode()).digest()
    )
    if limit is None or limit >= len(rows):
        return rows
    by_song = {}
    for row in rows:
        by_song.setdefault(row["song_key"], []).append(row)
    chosen = []
    song_order = sorted(
        by_song,
        key=lambda key: hashlib.sha256(f"{VERSION}:song:{key}".encode()).digest(),
    )
    while len(chosen) < limit:
        added = False
        for key in song_order:
            if by_song[key] and len(chosen) < limit:
                chosen.append(by_song[key].pop(0))
                added = True
        if not added:
            break
    return chosen


def assert_pair_splits_disjoint(train_rows, valid_rows):
    train_songs = {row["song_key"] for row in train_rows}
    valid_songs = {row["song_key"] for row in valid_rows}
    if train_songs & valid_songs:
        raise ValueError("Training and validation pair splits share song keys")

    recording_keys = tuple(
        f"{side}_{digest}"
        for side in ("a", "b")
        for digest in ("sha256", "source_md5")
    )
    train_recordings = {
        row[key]
        for row in train_rows
        for key in recording_keys
        if row.get(key)
    }
    valid_recordings = {
        row[key]
        for row in valid_rows
        for key in recording_keys
        if row.get(key)
    }
    if train_recordings & valid_recordings:
        raise ValueError("Training and validation pair splits share recordings")

def train(args):
    data = Path(args.data).resolve(strict=True)
    annotation_provenance = load_annotation_provenance(data)
    run_dir = Path(args.run_dir).resolve()
    last_path = run_dir / "last.pt"
    train_rows = list(records(data / "train.jsonl"))
    validation_manifest = data / "valid.jsonl"
    real_valid = list(records(validation_manifest))
    _resolve_manifest_paths(train_rows, data)
    _resolve_manifest_paths(real_valid, data)
    real_train = select_real_pairs(train_rows, args.max_real_pairs)
    train_songs = {row["song_key"] for row in real_train}
    real_valid = [row for row in real_valid if row["song_key"] not in train_songs]
    validation_bytes = validation_manifest.read_bytes()
    manifest_hash = hashlib.sha256(
        (data / "train.jsonl").read_bytes() + validation_bytes
    ).hexdigest()
    if args.epochs < 1 or args.save_every_steps < 1 or not 0 <= args.workers <= 6:
        raise ValueError(
            "epochs/save interval must be positive and workers must be 0..6"
        )
    if args.max_real_pairs is not None and args.max_real_pairs < 1:
        raise ValueError("--max-real-pairs must be positive")
    if args.resume and (args.init_checkpoint or args.from_pretrained_base or not last_path.is_file()):
        raise ValueError("--resume requires last.pt and no --init-checkpoint")
    if not args.resume and bool(args.init_checkpoint) == args.from_pretrained_base:
        raise ValueError("Start with exactly one of --from-pretrained-base or --init-checkpoint")
    if not args.resume and run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {run_dir}")
    if args.max_real_pairs is not None:
        real_train = real_train[: args.max_real_pairs]
        allowed_songs = {row["song_key"] for row in real_train}
        real_valid = [row for row in real_valid if row["song_key"] not in allowed_songs]
    if not real_train or not real_valid:
        raise ValueError("Need nonempty, song-disjoint real train and valid splits")
    assert_pair_splits_disjoint(real_train, real_valid)
    resume_state = (
        torch.load(last_path, map_location="cpu", weights_only=True)
        if args.resume else None
    )
    saved_config = resume_state["config"] if resume_state else {}
    initial_blob = args.init_checkpoint.read_bytes() if args.init_checkpoint else None
    initial_state = (
        torch.load(io.BytesIO(initial_blob), map_location="cpu", weights_only=True)
        if initial_blob is not None else {}
    )
    source_state = resume_state or initial_state
    source_model = source_state.get("model", source_state)
    source_boundary = source_model.get("phone_boundaries", {})
    if source_boundary.get("source", "projection") != "projection":
        raise ValueError("Use train_boundary_context.py for a paired backbone boundary checkpoint")
    saved_boundary_training = saved_config.get("boundary_training", {})
    args.boundary_only = (
        bool(saved_boundary_training) if args.boundary_only is None else args.boundary_only
    )
    if not args.boundary_only and args.boundary_learning_rate is not None:
        raise ValueError("--boundary-learning-rate requires --boundary-only")
    args.boundary_head = args.boundary_head or source_boundary.get("architecture", "conv3")
    args.boundary_learning_rate = (
        args.boundary_learning_rate if args.boundary_learning_rate is not None
        else saved_boundary_training.get("learning_rate", 1e-4)
    )
    if args.boundary_only:
        if not source_model or args.from_pretrained_base or args.optimizer != "adamw":
            raise ValueError("--boundary-only requires --init-checkpoint or --resume and AdamW")
        args.no_replay = True
    if args.reset_boundary_head and (args.resume or not args.init_checkpoint):
        raise ValueError("--reset-boundary-head requires a new run with --init-checkpoint")
    negative_index = {} if args.boundary_only else hard_negative_index(real_train)
    saved_phone_config = saved_config.get("phone_type_supervision", {})
    saved_boundary_config = saved_config.get("phone_boundary_supervision", {})
    args.phone_type_weight = (
        args.phone_type_weight
        if args.phone_type_weight is not None
        else saved_phone_config.get("weight", 0.0 if args.resume else 0.10)
    )
    if args.boundary_only:
        args.phone_type_weight = source_model.get("phone_types", {}).get("weight", 0.0)
    args.phone_type_language = (
        args.phone_type_language or saved_phone_config.get("language", "auto")
    )
    args.phone_boundary_weight = (
        args.phone_boundary_weight
        if args.phone_boundary_weight is not None
        else saved_boundary_config.get(
            "weight", (source_boundary.get("weight", 0.10) if args.boundary_only
                       else 0.10 if args.phone_type_weight > 0 else 0.0)
        )
    )
    if not np.isfinite(args.phone_type_weight) or args.phone_type_weight < 0:
        raise ValueError("--phone-type-weight must be finite and nonnegative")
    if not np.isfinite(args.phone_boundary_weight) or args.phone_boundary_weight < 0:
        raise ValueError("--phone-boundary-weight must be finite and nonnegative")
    if (args.phone_type_weight > 0 or args.phone_boundary_weight > 0) and args.phone_type_language not in (
        "auto", "zh", "ja", "en"
    ):
        raise ValueError("Unsupported phone supervision language")
    if args.boundary_only and args.phone_boundary_weight <= 0:
        raise ValueError("--boundary-only requires positive --phone-boundary-weight")
    if args.reset_boundary_head and args.phone_boundary_weight <= 0:
        raise ValueError("--reset-boundary-head requires positive --phone-boundary-weight")
    target_version = (
        saved_boundary_config.get("target_version", LEGACY_BOUNDARY_TARGET_VERSION)
        if args.resume and saved_boundary_config else BOUNDARY_TARGET_VERSION
    )
    boundary_examples = None
    if args.boundary_only:
        train_paths = {_feature_path(row[side + "_feature_path"]).resolve()
                       for row in real_train for side in ("a", "b")}
        valid_paths = {_feature_path(row[side + "_feature_path"]).resolve()
                       for row in real_valid for side in ("a", "b")}
        if train_paths & valid_paths:
            raise ValueError("Boundary training and validation share audio paths")
        boundary_examples = boundary_training_examples(
            real_train, args.phone_type_language, _feature_path,
            window_seconds=args.window_seconds, window_step_seconds=args.window_step_seconds,
        )

    run_dir.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    model = EditModel(args.device, "dual-cvec")
    if args.phone_type_weight > 0:
        model.enable_phone_types(args.phone_type_weight)
    if args.phone_boundary_weight > 0:
        model.enable_phone_boundaries(args.phone_boundary_weight, args.boundary_head)
    runtime = Runtime(args.device, model, acceleration="torch", teacher_cache=True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if args.boundary_only:
        parameters = freeze_for_boundary_training(model)
        optimizer = torch.optim.AdamW(parameters, lr=args.boundary_learning_rate, weight_decay=0.01)
        print(f"Boundary-only: {len(boundary_examples):,} unique recording windows; "
              f"head={args.boundary_head}; lr={args.boundary_learning_rate:g}; "
              "alignment and projections frozen", flush=True)
    elif args.optimizer == "muon":
        muon_parameters, adamw_parameters = _split_muon_parameters(
            model.named_parameters()
        )
        optimizer = MuonWithAdamW(
            muon_parameters,
            adamw_parameters,
            muon_learning_rate=args.muon_learning_rate,
            muon_weight_decay=args.muon_weight_decay,
            adamw_learning_rate=args.learning_rate,
            weight_decay=0.01,
        )
        print(
            "Optimizer: Muon for ContentVec projections ("
            f"{sum(parameter.numel() for parameter in muon_parameters):,} matrix parameters; "
            f"AdamW for {sum(parameter.numel() for parameter in adamw_parameters):,} other parameters)",
            flush=True,
        )
    else:
        # Keep the legacy optimizer parameter order for checkpoint resumes.
        adamw_parameters = [*model.base.parameters(), model.offset]
        if model.phone_type_head is not None:
            adamw_parameters.extend(model.phone_type_head.parameters())
        if model.phone_boundary_head is not None:
            adamw_parameters.extend(model.phone_boundary_head.parameters())
        optimizer = torch.optim.AdamW(
            [{"params": adamw_parameters, "lr": args.learning_rate}],
            weight_decay=0.01,
        )
    config = {
        "version": VERSION,
        "pair_manifest_sha256": manifest_hash,
        "training_data": str(data),
        "validation_data": str(data),
        "validation_protocol": "aafa_paired_clips_v1",
        "epochs": args.epochs,
        "seed": args.seed,
        "real_pairs_per_epoch": len(real_train),
        "synthetic_replay_per_epoch": 0 if args.no_replay else len(real_train),
        "features": "dual-cvec",
        "learning_rate": args.learning_rate,
        **(
            {
                "optimizer": "muon",
                "muon_learning_rate": args.muon_learning_rate,
                "muon_weight_decay": args.muon_weight_decay,
            }
            if args.optimizer == "muon"
            else {}
        ),
        "minimum_hit50": args.minimum_hit50,
        "audio_workers": args.workers,
        "max_real_pairs": args.max_real_pairs,
        "window_training_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("window_training.py").read_bytes()
        ).hexdigest(),
        "validation_window_seconds": args.window_seconds,
        "validation_window_step_seconds": args.window_step_seconds,
        "train_song_keys": sorted({row["song_key"] for row in real_train}),
        "valid_song_keys": sorted({row["song_key"] for row in real_valid}),
    }
    if annotation_provenance is not None:
        config["annotation_provenance"] = annotation_provenance
    if args.phone_type_weight > 0:
        config["phone_type_supervision"] = {
            "version": "vowel-consonant-v1",
            "language": args.phone_type_language,
            "weight": args.phone_type_weight,
            "boundary_margin_seconds": 0.01,
            "unknown_label_policy": "ignore",
        }
    if args.phone_boundary_weight > 0:
        config["phone_boundary_supervision"] = {
            "version": "phone-onset-offset-v1",
            "architecture": args.boundary_head,
            "target_version": target_version,
            "language": args.phone_type_language,
            "weight": args.phone_boundary_weight,
            "target_sigma_seconds": 0.02,
            "validation_tolerance_seconds": 0.03,
            "unknown_region_policy": "ignore",
        }
    if args.boundary_only:
        config["boundary_training"] = {
            "version": "unique-recording-windows-v1",
            "learning_rate": args.boundary_learning_rate,
            "windows_per_epoch": len(boundary_examples),
            "loss": "unscaled boundary BCE averaged over both projection roles",
            "frozen": "all parameters except phone_boundary_head",
        }
    epoch = cursor = step = 0
    best = None
    best_boundary = None
    counts = Counter()
    initializer = {}
    if args.resume:
        state = resume_state
        if not resume_config_matches(state["config"], config):
            raise ValueError(
                "Real-pair manifest or optimizer schedule differs from checkpoint"
            )
        has_saved_boundary_head = "phone_boundaries" in state["model"]
        adding_boundary_head = (
            args.phone_boundary_weight > 0 and not has_saved_boundary_head
        )
        model.restore(
            state["model"],
            initialize_phone_types=args.phone_type_weight > 0,
            initialize_phone_boundaries=args.phone_boundary_weight > 0,
            load_phone_types=args.phone_type_weight > 0,
            load_phone_boundaries=args.phone_boundary_weight > 0,
        )
        optimizer_state = state["optimizer"]
        if adding_boundary_head:
            optimizer_state = optimizer_state_with_added_parameters(
                optimizer_state, optimizer,
                sum(1 for _ in model.phone_boundary_head.parameters()),
            )
        optimizer.load_state_dict(optimizer_state)
        epoch, cursor, step = state["epoch"], state["cursor"], state["step"]
        if args.epochs < epoch:
            raise ValueError(
                f"--epochs is the total target and must be at least the "
                f"{epoch} completed epochs in last.pt"
            )
        best = state["best"]
        best_boundary = state.get("best_boundary")
        counts.update(state["counts"])
        initializer = state["initializer"]
        dump(
            run_dir / "config.json",
            {
                **config,
                "initializer": initializer,
                "train_songs": config["train_song_keys"],
                "valid_songs": config["valid_song_keys"],
            },
        )
    elif args.from_pretrained_base:
        # EditModel's constructor has already strictly loaded the configured AAFA
        # JEBF base checkpoint; record its identity for reproducible resumes.
        source = Path(model.base.base_checkpoint)
        initializer = {
            "path": str(source),
            "sha256": model.base.base_checkpoint_sha256,
            "source": "pretrained JEBF weights",
        }
        dump(run_dir / "config.json", {**config, "initializer": initializer})
    else:
        initial_model = dict(initial_state.get("model", initial_state))
        if args.reset_boundary_head:
            initial_model.pop("phone_boundaries", None)
        model.restore(
            initial_model,
            initialize_phone_types=args.phone_type_weight > 0,
            initialize_phone_boundaries=args.phone_boundary_weight > 0,
            load_phone_types=args.phone_type_weight > 0,
            load_phone_boundaries=args.phone_boundary_weight > 0,
        )
        initializer = {
            "path": str(args.init_checkpoint.resolve()),
            "sha256": hashlib.sha256(initial_blob).hexdigest(),
            "source_epoch": initial_state.get("epoch"),
            "reset_boundary_head": args.reset_boundary_head,
        }
        dump(
            run_dir / "config.json",
            {
                **config,
                "initializer": initializer,
                "train_songs": config["train_song_keys"],
                "valid_songs": config["valid_song_keys"],
            },
        )

    model.phone_boundary_target_version = target_version
    if args.boundary_only:
        freeze_for_boundary_training(model)

    def save(current_epoch, next_pair):
        checkpoint(
            last_path,
            {
                "model": model.state(),
                "optimizer": optimizer.state_dict(),
                "config": config,
                "epoch": current_epoch,
                "cursor": next_pair,
                "step": step,
                "best": best,
                "best_boundary": best_boundary,
                "counts": dict(counts),
                "initializer": initializer,
            },
        )

    if args.boundary_only and not args.resume:
        print("Evaluating the initial boundary head at 30 ms / threshold 0.5", flush=True)
        baseline = {
            "epoch": 0, "step": 0, "baseline": True,
            "phone_boundary_validation": validate_phone_boundaries(
                runtime, real_valid, args.phone_type_language,
                window_seconds=args.window_seconds,
                window_step_seconds=args.window_step_seconds,
            ),
        }
        best_boundary = save_best_boundary(run_dir, model, baseline, initializer, best_boundary)
        dump(run_dir / "valid-00.json", baseline)
        save(0, 0)

    for current_epoch in range(epoch, args.epochs):
        started = time.perf_counter()
        if args.boundary_only:
            shuffled = boundary_examples.copy()
            random.Random(f"boundary:{args.seed}:{current_epoch}").shuffle(shuffled)
            if not 0 <= cursor <= len(shuffled):
                raise ValueError("Boundary checkpoint cursor exceeds training windows")
            with tqdm(total=len(shuffled), initial=cursor,
                      desc=f"Boundary {current_epoch + 1}/{args.epochs}", unit="window",
                      ascii=True, dynamic_ncols=True, mininterval=0.6) as bar:
                for position in range(cursor, len(shuffled)):
                    loss = boundary_training_step(runtime, shuffled[position], optimizer, parameters)
                    if loss is None:
                        counts["unlabelled_windows"] += 1
                    else:
                        step += 1
                        counts["boundary_windows"] += 1
                        counts["boundary_loss_sum"] += loss
                        bar.set_postfix(boundary=f"{loss:.3f}", refresh=False)
                    bar.update(1)
                    if loss is not None and step % args.save_every_steps == 0:
                        save(current_epoch, position + 1)
        else:
            shuffled = real_train.copy()
            random.Random(f"real-pair:{args.seed}:{current_epoch}").shuffle(shuffled)
            synthetic = [] if args.no_replay else make_synthetic_replay(current_epoch, args.seed, len(shuffled))
            steps_per_pair = 1 if args.no_replay else 2
            model.eval()
            started = time.perf_counter()
            with tqdm(
                total=steps_per_pair * len(shuffled),
                initial=steps_per_pair * cursor,
                desc=f"Real takes {current_epoch + 1}/{args.epochs}",
                unit="pair",
                ascii=True,
                dynamic_ncols=True,
                mininterval=0.6,
            ) as bar:
                prepared_pairs = ordered_real_pairs(
                    shuffled, current_epoch, args.seed, args.workers, negative_index,
                    start=cursor,
                    phone_type_language=(
                        args.phone_type_language
                        if (args.phone_type_weight > 0 or args.phone_boundary_weight > 0)
                        else None
                    ),
                )
                for position, (row, prepared) in enumerate(prepared_pairs, start=cursor):
                    step_before_pair = step
                    teacher, student = encode_real_pair(runtime, prepared)
                    label = prepared["label"]
                    optimizer.zero_grad(set_to_none=True)
                    real_loss = training_loss(model, teacher, student, None, [label])
                    if not torch.isfinite(real_loss):
                        raise ValueError(f"Nonfinite real-pair loss {row['id']}")
                    real_loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    step += 1
                    counts["real_pairs"] += 1
                    counts["role_swaps"] += int(prepared["swapped"])
                    counts.update(prepared["augmentation"])
                    bar.set_postfix(real=f"{real_loss.item():.2f}", refresh=False)
                    bar.update(1)

                    if args.no_replay:
                        if step % args.save_every_steps == 0:
                            save(current_epoch, position + 1)
                        continue
                    synthetic_row, synthetic_plan = synthetic[position % len(synthetic)]
                    sf_a, sf_b, labels, edit, kind, _ = prepare_example(
                        runtime, synthetic_row, synthetic_plan, current_epoch, args.seed,
                        phone_type_language=(
                            args.phone_type_language
                            if (args.phone_type_weight > 0 or args.phone_boundary_weight > 0)
                            else None
                        ),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    replay_loss = training_loss(model, sf_a, sf_b.cvec, None, labels, edit)
                    if not torch.isfinite(replay_loss):
                        raise ValueError(f"Nonfinite replay loss {synthetic_row['id']}")
                    replay_loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    step += 1
                    counts["synthetic_replay"] += 1
                    counts["replay_" + kind] += 1
                    bar.set_postfix(
                        real=f"{real_loss.item():.2f}",
                        replay=f"{replay_loss.item():.2f}",
                        refresh=False,
                    )
                    bar.update(1)

                    next_pair = position + 1
                    if (
                        step // args.save_every_steps
                        > step_before_pair // args.save_every_steps
                    ):
                        save(current_epoch, next_pair)
        pair_validation = validate(runtime, real_valid)
        report = {
            "epoch": current_epoch + 1,
            "step": step,
            "counts": dict(counts),
            "real_take_validation": pair_validation,
            "checkpoint_selection_validation": "aafa_paired_clips_v1",
            "synthetic_mistake_validation": None if args.no_replay else benchmark(
                runtime,
                japanese("valid", 1),
                progress=True,
                description=f"Replay validation {current_epoch + 1}",
            )["summary"],
            "phone_type_validation": (
                validate_phone_types(
                    runtime,
                    real_valid,
                    args.phone_type_language,
                    window_seconds=args.window_seconds,
                    window_step_seconds=args.window_step_seconds,
                )
                if model.phone_type_head is not None
                else None
            ),
            "phone_boundary_validation": (
                validate_phone_boundaries(
                    runtime,
                    real_valid,
                    args.phone_type_language,
                    window_seconds=args.window_seconds,
                    window_step_seconds=args.window_step_seconds,
                )
                if model.phone_boundary_head is not None
                else None
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
        validation_metrics = pair_validation
        hit50 = validation_metrics["song_macro_a_to_b_hit50"]
        coverage = validation_metrics["song_macro_a_to_b_coverage"]
        score, eligible = checkpoint_selection_score(
            hit50, coverage, args.minimum_hit50
        )
        report["checkpoint_selection"] = {
            "metric": "song_macro_a_to_b_coverage",
            "minimum_song_macro_a_to_b_hit50": args.minimum_hit50,
            "song_macro_a_to_b_hit50": hit50,
            "song_macro_a_to_b_coverage": coverage,
            "eligible": eligible,
            "score": list(score),
        }
        best_boundary = save_best_boundary(run_dir, model, report, initializer, best_boundary)
        dump(run_dir / f"valid-{current_epoch + 1:02}.json", report)
        if best is None or score > tuple(best):
            best = list(score)
            checkpoint(
                run_dir / "best.pt",
                {
                    **model.state(),
                    "epoch": current_epoch + 1,
                    "real_take_validation": report["real_take_validation"],
                    "validation_protocol": report["checkpoint_selection_validation"],
                    "checkpoint_selection": report["checkpoint_selection"],
                    "initializer": initializer,
                },
            )
        cursor = 0
        counts.clear()
        save(current_epoch + 1, 0)
        phone_metrics = report.get("phone_type_validation")
        phone_summary = ""
        if phone_metrics and phone_metrics.get("balanced_accuracy") is not None:
            recall = phone_metrics["recall"]
            phone_summary = (
                "; phone-type balanced-acc="
                f"{phone_metrics['balanced_accuracy']:.3f}"
                f" (vowel={recall['vowel']:.3f}, "
                f"consonant={recall['consonant']:.3f})"
            )
        boundary_metrics = report.get("phone_boundary_validation")
        boundary_summary = ""
        if boundary_metrics is not None:
            boundary_summary = (
                "; phone-boundary F1 "
                f"onset={boundary_metrics['onset']['f1']:.3f}, "
                f"offset={boundary_metrics['offset']['f1']:.3f} "
                f"(tol={boundary_metrics['onset']['tolerance_ms']:.0f}ms)"
            )
        tqdm.write(
            f"Saved epoch {current_epoch + 1}. "
            "Paired "
            f"coverage={coverage:.3f}; "
            f"hit@50ms={hit50:.3f}; eligible={eligible} "
            f"(minimum {args.minimum_hit50:.3f})"
            f"{phone_summary}{boundary_summary}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PAIR_DATA)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--from-pretrained-base", dest="from_pretrained_base",
                        action="store_true",
                        help="Initialize from the configured pretrained JEBF checkpoint; see AAFA_BASE_CHECKPOINT.")
    parser.add_argument("--no-replay", action="store_true",
                        help="Train and validate only on the supplied pair manifests.")
    parser.add_argument("--run-dir", type=Path, default=OUT / "aafa_real_take_ft")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument(
        "--max-real-pairs",
        type=int,
        help="stratified short smoke run; leave unset for all pairs",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--phone-type-weight", type=float,
        help="enable coarse vowel/consonant supervision from paired phone TextGrid labels (suggested start: 0.10)",
    )
    parser.add_argument(
        "--phone-type-language", choices=("auto", "zh", "ja", "en"),
        help="phone inventory used by coarse vowel/consonant targets",
    )
    parser.add_argument(
        "--phone-boundary-weight", type=float,
        help="weight for TextGrid phone onset/offset supervision (suggested start: 0.10)",
    )
    parser.add_argument(
        "--boundary-only", action="store_true", default=None,
        help="freeze alignment and projections; train only the boundary head on unique recordings",
    )
    parser.add_argument(
        "--boundary-learning-rate", type=float,
        help="AdamW learning rate for --boundary-only (default: 1e-4; inherited on resume)",
    )
    parser.add_argument(
        "--boundary-head", choices=("conv3", "residual"),
        help="boundary head architecture; inherited from checkpoint, otherwise conv3",
    )
    parser.add_argument(
        "--reset-boundary-head", action="store_true",
        help="initialize a fresh boundary head when starting from an existing alignment checkpoint",
    )
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--muon-learning-rate", type=float, default=1e-4)
    parser.add_argument("--muon-weight-decay", type=float, default=0.002)
    parser.add_argument(
        "--minimum-hit50",
        type=float,
        default=DEFAULT_MINIMUM_HIT50,
        help="coverage selection guardrail; default 0.90 is about 1 percentage point below V7 validation",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--window-seconds", type=float, default=WINDOW_SECONDS)
    parser.add_argument("--window-step-seconds", type=float, default=WINDOW_STEP_SECONDS)
    parser.add_argument(
        "--save-every-steps",
        type=int,
        help="save resumable training state every N optimizer steps (default: 10000)",
    )
    parser.add_argument("--save-every-pairs", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.save_every_steps is not None and args.save_every_pairs is not None:
        parser.error("use only one of --save-every-steps and --save-every-pairs")
    if args.save_every_pairs is not None:
        args.save_every_steps = (1 if args.no_replay else 2) * args.save_every_pairs
    elif args.save_every_steps is None:
        args.save_every_steps = 10_000
    torch.set_num_threads(2)
    if (args.epochs < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0
            or (args.optimizer == "muon" and (
                not np.isfinite(args.muon_learning_rate)
                or args.muon_learning_rate <= 0
                or not np.isfinite(args.muon_weight_decay)
                or args.muon_weight_decay < 0
            ))
            or args.save_every_steps < 1
            or not np.isfinite(args.window_seconds)
            or not np.isfinite(args.window_step_seconds)
            or args.window_seconds <= 0 or args.window_step_seconds <= 0
            or args.window_step_seconds > args.window_seconds
            or not 0.0 <= args.minimum_hit50 <= 1.0):
        raise ValueError(
            "epochs, learning rate, save interval, and sliding windows must be valid, "
            "and minimum hit@50 must be in [0, 1]"
        )
    if args.phone_type_weight is not None and (
        not np.isfinite(args.phone_type_weight) or args.phone_type_weight < 0
    ):
        raise ValueError("--phone-type-weight must be finite and nonnegative")
    if args.phone_boundary_weight is not None and (
        not np.isfinite(args.phone_boundary_weight) or args.phone_boundary_weight < 0
    ):
        raise ValueError("--phone-boundary-weight must be finite and nonnegative")
    if args.resume and args.init_checkpoint:
        raise ValueError("--resume and --init-checkpoint cannot be combined")
    if args.boundary_learning_rate is not None and (
        not np.isfinite(args.boundary_learning_rate) or args.boundary_learning_rate <= 0
    ):
        raise ValueError("--boundary-learning-rate must be positive and finite")
    train(args)


if __name__ == "__main__":
    main()
