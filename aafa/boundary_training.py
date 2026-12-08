"""Boundary-only training from unique annotated recordings in a pair manifest."""

from pathlib import Path

import numpy as np
import torch

from .features import SR
from .phone_types import (
    IGNORE,
    boundary_metrics_from_counts,
    phone_boundary_intervals_from_phones,
    phone_boundary_loss,
    phone_boundary_targets,
)


def boundary_training_examples(rows, language, resolve_path, *, window_seconds,
                               window_step_seconds):
    """Union trusted phone spans per recording; pair frequency must not weight it."""
    if (not np.isfinite([window_seconds, window_step_seconds]).all()
            or not 0 < window_step_seconds <= window_seconds <= 40):
        raise ValueError("Invalid boundary training windows")
    recordings = {}
    for row in rows:
        intervals = phone_boundary_intervals_from_phones(row["phones_samples"], language)
        sample_rate = float(row.get("sample_rate", SR))
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("Invalid boundary annotation sample rate")
        for side, role in (("a", "teacher"), ("b", "student")):
            path = Path(resolve_path(row[side + "_feature_path"])).resolve()
            duration = float(row[side + "_duration_s"])
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid recording duration: {path}")
            recording = recordings.setdefault(path, {
                "path": path, "duration": duration, "intervals": set(),
            })
            if abs(recording["duration"] - duration) > 0.01:
                raise ValueError(f"Inconsistent boundary training duration: {path}")
            recording["intervals"].update(
                (start / sample_rate, end / sample_rate)
                for start, end, _, _ in intervals[role]
            )
    examples = []
    for path, recording in sorted(recordings.items()):
        duration = recording["duration"]
        intervals = sorted(recording["intervals"])
        if not intervals:
            continue
        # Preserve true annotation edges outside the window. Clipping them would
        # create artificial onset/offset targets at the crop itself.
        starts = [0.0]
        while starts[-1] + window_seconds < duration:
            starts.append(starts[-1] + window_step_seconds)
        for index, start in enumerate(starts):
            end = min(start + window_seconds, duration)
            core_start = (0.0 if index == 0 else
                          0.5 * (starts[index - 1] + start + window_seconds))
            core_end = (duration if index + 1 == len(starts) else
                        0.5 * (start + window_seconds + starts[index + 1]))
            if not any(left < core_end and right > core_start for left, right in intervals):
                continue
            reference = {"path": path}
            if start > 0 or end < duration:
                reference["crop"] = (start, end)
            examples.append({
                "reference": reference, "start": start,
                "core": (core_start, core_end), "intervals": intervals,
            })
    if not examples:
        raise ValueError("No annotated boundary training windows")
    return examples


def freeze_for_boundary_training(model):
    """Freeze every alignment/type parameter, including both input projections."""
    if model.phone_boundary_head is None:
        raise ValueError("Boundary-only training requires a boundary head")
    model.requires_grad_(False)
    model.phone_boundary_head.requires_grad_(True)
    model.eval()
    return list(model.phone_boundary_head.parameters())


def boundary_training_step(runtime, example, optimizer, parameters):
    """Train both projection roles against one recording; no alignment loss."""
    model = runtime.model
    features = runtime.teacher(example["reference"])
    times = np.asarray(features.t) + example["start"]
    targets = phone_boundary_targets(
        times, example["intervals"], 1.0, version=model.phone_boundary_target_version,
    )
    core_start, core_end = example["core"]
    targets[(times < core_start) | (times >= core_end)] = IGNORE
    if not np.any(targets != IGNORE):
        return None
    optimizer.zero_grad(set_to_none=True)
    loss = torch.stack([
        phone_boundary_loss(model.phone_boundary_logits(features, role), targets)
        for role in ("teacher", "student")
    ]).mean()
    if not torch.isfinite(loss):
        raise ValueError(f"Nonfinite boundary loss: {example['reference']['path']}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def combined_boundary_metrics(metrics):
    """Micro-average onset and offset event counts at the same fixed tolerance."""
    edges = [metrics[edge] for edge in ("onset", "offset")]
    if edges[0]["tolerance_ms"] != edges[1]["tolerance_ms"]:
        raise ValueError("Cannot combine different boundary matching tolerances")
    return boundary_metrics_from_counts(
        *(sum(edge[key] for edge in edges)
          for key in ("true_positive", "false_positive", "false_negative")),
        edges[0]["tolerance_ms"] / 1000.0,
    )
