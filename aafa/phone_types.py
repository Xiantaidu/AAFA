"""Coarse phone-type and boundary supervision from existing phone intervals.

Mandarin finals retain the TextGrid's granularity: an entire nasal final such
as ``ang`` is a vowel/rime interval, not a claim about its internal nasal coda.
Silence, breaths, unlabelled frames and unsupported phones are never consonants.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VERSION = "vowel-consonant-v1"
CLASSES = ("vowel", "consonant")
BOUNDARY_VERSION = "phone-onset-offset-v1"
BOUNDARY_TARGET_VERSION = "symmetric-known-v2"
LEGACY_BOUNDARY_TARGET_VERSION = "phone-interior-v1"
IGNORE = -100
BOUNDARY_MARGIN_SECONDS = 0.01
BOUNDARY_SIGMA_SECONDS = 0.02
VOWELS = {
    "zh": frozenset("a o e i u v ai ei ao ou an en ang eng ong ia ie iao iu ian in iang ing iong ua uo uai ui uan un uang ueng ve van vn er i0 ir".split()),
    "ja": frozenset("a i u e o A I U E O".split()),
    "en": frozenset("aa ae ah ao aw ax ay eh er ey ih iy ow oy uh uw".split()),
}
CONSONANTS = {
    "zh": frozenset("b p m f d t n l g k h j q x zh ch sh r z c s y w y0 ng".split()),
    "ja": frozenset("N b by ch cl d dy f g gw gy h hy j k kw ky m my n ny p py r ry s sh t ts ty v w y z".split()),
    "en": frozenset("b ch d dh dx f g hh jh k l m n ng p r s sh t th v w y z zh".split()),
}
EVENTS = frozenset(("", "SP", "AP", "EP", "GS", "sil", "pau", "br", "<unk>", "unk", "um"))
_EVENTS_CASEFOLD = frozenset(value.casefold() for value in EVENTS)
MANDARIN_MARKERS = frozenset(
    "ai an ang ao ei en eng ia ian iang iao ie in ing iong iu ong ou ua uai uan uang ueng ve van vn y0 i0 ir".split()
)
JAPANESE_MARKERS = frozenset(
    "N cl ts by dy gw gy hy kw ky my ny py ry ty".split()
)
ENGLISH_MARKERS = frozenset(
    "aa ae ah aw ax ay eh ey ih iy ow oy uh uw dh dx hh jh th".split()
)


def resolve_phone_language(symbols, language="auto"):
    """Resolve a mixed or default-language inventory before mapping its phones."""
    if language != "auto":
        if language not in VOWELS:
            raise ValueError(f"Unsupported phone language: {language}")
        return language
    values = {str(value).strip() for value in symbols}
    prefixes = {value.split("/", 1)[0] for value in values if "/" in value}
    explicit = prefixes & VOWELS.keys()
    if len(explicit) == 1:
        return next(iter(explicit))
    if len(explicit) > 1:
        return "auto"
    if values & ENGLISH_MARKERS:
        return "en"
    if values & JAPANESE_MARKERS:
        return "ja"
    if values & MANDARIN_MARKERS:
        return "zh"
    # The current primary real-pair corpus is Mandarin; ambiguous single phones
    # (notably v) follow that inventory unless callers specify a language.
    return "zh"


def phone_type(symbol, language):
    """Map a known phone to one of two classes; return IGNORE for unknowns.

    TIFA language prefixes take precedence. Case matters (e.g. Japanese N).
    No rule of the form 'not a vowel => consonant' is used.
    """
    symbol = str(symbol).strip()
    language = resolve_phone_language([symbol], language)
    if "/" in symbol:
        _prefix, symbol = symbol.split("/", 1)
    if symbol in EVENTS:
        return IGNORE
    if symbol in VOWELS.get(language, ()):
        return 0
    if symbol in CONSONANTS.get(language, ()):
        return 1
    return IGNORE


def is_boundary_phone(symbol):
    """Whether a TextGrid label denotes a phone with usable acoustic edges.

    Boundary supervision may use phones outside the coarse vowel/consonant
    inventory. Only silence, breath/event, and unknown labels are excluded.
    """
    symbol = str(symbol).strip()
    if "/" in symbol:
        _prefix, symbol = symbol.split("/", 1)
    return symbol.casefold() not in _EVENTS_CASEFOLD


def segment_phone_types(phones, segments, language):
    """Associate original segment IDs with phone classes before augmentation.

    IDs need not equal positions in phones_samples: some manifests omit pauses.
    """
    language = resolve_phone_language((row[0] for row in phones), language)
    lookup = {tuple(row[1:]): row[0] for row in phones}
    types = {}
    for kind, a0, a1, b0, b1, index in segments:
        if kind != "real_phone":
            continue
        key = (a0, a1, b0, b1)
        if key not in lookup:
            raise ValueError(f"Missing phone annotation for segment {index}")
        symbol = lookup[key]
        category = phone_type(symbol, language)
        if index in types and types[index] != category:
            raise ValueError(f"Conflicting phone types for segment {index}")
        types[index] = category
    return types


def phone_type_intervals_from_phones(phones, language, edit=None):
    """Build targets from TIFA phones while composing an optional student edit.

    Inserted/replaced audio has no safe transcript target, so it stays ignored.
    Phones after a deletion/replacement follow the edited student timeline.
    """
    language = resolve_phone_language((row[0] for row in phones), language)
    teacher, student = [], []
    left = right = delta = None
    if edit is not None:
        left, right = edit.cut0, edit.cut1
        delta = edit.put - (right - left)
    for row in phones:
        if len(row) < 5:
            raise ValueError("Phone interval must have a symbol and four sample bounds")
        symbol, a0, a1, b0, b1 = row[:5]
        category = phone_type(symbol, language)
        if category == IGNORE:
            continue
        if a1 > a0:
            teacher.append([category, a0, a1])
        if b1 <= b0:
            continue
        if edit is None or b1 <= left:
            student.append([category, b0, b1])
        elif b0 >= right:
            student.append([category, b0 + delta, b1 + delta])
        elif right == left:
            # Inserted audio is unknown; preserve any labelled phone flanks.
            if b0 < left:
                student.append([category, b0, left])
            if b1 > left:
                student.append([category, left + edit.put, b1 + edit.put])
        # A phone touched by a deletion or replacement is ambiguous and ignored.
    return {"teacher": teacher, "student": student}


def phone_boundary_intervals_from_phones(phones, language, edit=None):
    """Phone spans plus true-edge flags after a synthetic insertion/deletion."""
    language = resolve_phone_language((row[0] for row in phones), language)
    teacher, student = [], []
    left = right = delta = None
    if edit is not None:
        left, right = edit.cut0, edit.cut1
        delta = edit.put - (right - left)
    for row in phones:
        symbol, a0, a1, b0, b1 = row[:5]
        if not is_boundary_phone(symbol):
            continue
        if a1 > a0:
            teacher.append([a0, a1, True, True])
        if b1 <= b0:
            continue
        if edit is None or b1 <= left:
            student.append([b0, b1, True, True])
        elif b0 >= right:
            student.append([b0 + delta, b1 + delta, True, True])
        elif right == left:
            if b0 < left:
                student.append([b0, left, True, False])
            if b1 > left:
                student.append([left + edit.put, b1 + edit.put, False, True])
        # Phones touched by deletion/replacement have no trustworthy edge targets.
    return {"teacher": teacher, "student": student}


def phone_boundary_indices(phones, segments, language):
    """Return original segment IDs whose TextGrid labels have phone boundaries."""
    resolve_phone_language((row[0] for row in phones), language)
    lookup = {tuple(row[1:]): row[0] for row in phones}
    result = set()
    for kind, a0, a1, b0, b1, index in segments:
        if kind != "real_phone":
            continue
        key = (a0, a1, b0, b1)
        if key not in lookup:
            raise ValueError(f"Missing phone annotation for segment {index}")
        if is_boundary_phone(lookup[key]):
            result.add(index)
    return result


def phone_boundary_intervals_from_segments(
    segments, eligible_indices, *, teacher_crop=None, student_crop=None, student_prefix=0,
):
    """Intersect each warped phone with each waveform's own crop, keeping true edges."""
    result = {"teacher": [], "student": []}
    for kind, a0, a1, b0, b1, index in segments:
        if kind != "real_phone" or index not in eligible_indices:
            continue
        for side, start, end, crop, prefix in (
            ("teacher", a0, a1, teacher_crop, 0),
            ("student", b0, b1, student_crop, student_prefix),
        ):
            origin = crop[0] if crop is not None else 0
            left = max(start, origin)
            right = min(end, crop[1]) if crop is not None else end
            if right > left:
                # None means the edge fell outside this crop. False is reserved
                # for a known non-phone edge such as a synthetic insertion.
                result[side].append([left - origin + prefix, right - origin + prefix,
                                     True if left == start else None,
                                     True if right == end else None])
    return result


def transformed_phone_intervals(segments, types):
    """Use final coordinates and mask regions whose transformed phone labels conflict."""
    raw = {"teacher": [], "student": []}
    for kind, a0, a1, b0, b1, index in segments:
        if kind != "real_phone":
            continue
        category = types[index]
        if category == IGNORE:
            continue
        for side, start, end in (("teacher", a0, a1), ("student", b0, b1)):
            if end > start:
                raw[side].append((category, int(start), int(end)))

    result = {"teacher": [], "student": []}
    for side, intervals in raw.items():
        boundaries = sorted({point for _, start, end in intervals for point in (start, end)})
        for start, end in zip(boundaries, boundaries[1:]):
            if end <= start:
                continue
            active = {
                category
                for category, interval_start, interval_end in intervals
                if interval_start <= start and end <= interval_end
            }
            # Cropping each side against a paired time map can create a small
            # overlap that was absent in the source TextGrid. Same-class overlap
            # remains valid coarse supervision; conflicting overlap is unknown.
            if len(active) != 1:
                continue
            category = next(iter(active))
            if result[side] and result[side][-1][0] == category and result[side][-1][2] == start:
                result[side][-1][2] = end
            else:
                result[side].append([category, start, end])
    return result


def frame_targets(times, intervals, sample_rate, margin=BOUNDARY_MARGIN_SECONDS):
    """Classify only annotated interiors on the actual feature-frame clock."""
    if not math.isfinite(sample_rate) or sample_rate <= 0 or not math.isfinite(margin) or margin < 0:
        raise ValueError("Invalid sample rate or boundary margin")
    times = np.asarray(times, dtype=np.float64)
    targets = np.full(times.shape, IGNORE, dtype=np.int64)
    for category, start, end in intervals:
        if category not in (0, 1) or not np.isfinite([start, end]).all() or end <= start:
            raise ValueError("Invalid phone-type interval")
        inside = (times >= start / sample_rate + margin) & (times < end / sample_rate - margin)
        if np.any(targets[inside] != IGNORE):
            raise ValueError("Overlapping phone-type intervals")
        targets[inside] = category
    return targets


def phone_boundary_targets(times, intervals, sample_rate,
                           sigma_seconds=BOUNDARY_SIGMA_SECONDS, *,
                           version=BOUNDARY_TARGET_VERSION):
    """Center each real edge on both sides within connected, annotated spans.

    Unknown gaps never receive targets or carry a Gaussian into another span.
    Cropped edges (None) stay ambiguous; synthetic non-edges (False) stay negative.
    The old target rule remains available for exact continuation of old runs.
    """
    if version == LEGACY_BOUNDARY_TARGET_VERSION:
        return _legacy_phone_boundary_targets(times, intervals, sample_rate, sigma_seconds)
    if version != BOUNDARY_TARGET_VERSION:
        raise ValueError(f"Unknown phone-boundary target version: {version}")
    times = np.asarray(times, dtype=np.float64)
    if (times.ndim != 1 or not np.isfinite(times).all()
            or not math.isfinite(sample_rate) or sample_rate <= 0
            or not math.isfinite(sigma_seconds) or sigma_seconds <= 0):
        raise ValueError("Invalid boundary frame clock or target width")
    spans = []
    for interval in intervals:
        if len(interval) == 2:
            start, end = interval
            onset = offset = True
        elif len(interval) == 4:
            start, end, onset, offset = interval
        else:
            raise ValueError("Phone boundary intervals need 2 or 4 values")
        if not np.isfinite([start, end]).all() or end <= start:
            raise ValueError("Invalid phone boundary interval")
        spans.append((start / sample_rate, end / sample_rate, onset, offset))

    targets = np.zeros((len(times), 2), dtype=np.float32)
    valid = np.zeros_like(targets, dtype=bool)
    ambiguous = np.zeros_like(valid)
    components = []
    for start, end, onset, offset in sorted(spans, key=lambda span: span[:2]):
        inside = (times >= start) & (times <= end)
        valid |= inside[:, None]
        if onset is None:
            ambiguous[:, 0] |= inside & (times < start + 3 * sigma_seconds)
        if offset is None:
            ambiguous[:, 1] |= inside & (times > end - 3 * sigma_seconds)
        if not components or start > components[-1][1] + 1e-9:
            components.append([start, end, [[], []]])
        else:
            components[-1][1] = max(components[-1][1], end)
        if onset:
            components[-1][2][0].append(start)
        if offset:
            components[-1][2][1].append(end)
    for start, end, edges in components:
        inside = (times >= start) & (times <= end)
        for channel, events in enumerate(edges):
            for event in events:
                values = np.exp(-0.5 * ((times[inside] - event) / sigma_seconds) ** 2)
                targets[inside, channel] = np.maximum(targets[inside, channel], values)
    targets[~valid | ambiguous] = float(IGNORE)
    return targets


def _legacy_phone_boundary_targets(times, intervals, sample_rate, sigma_seconds):
    """Original one-sided labels, only used when resuming a legacy experiment."""
    times = np.asarray(times, dtype=np.float64)
    if (times.ndim != 1 or not math.isfinite(sample_rate) or sample_rate <= 0
            or not math.isfinite(sigma_seconds) or sigma_seconds <= 0):
        raise ValueError("Invalid boundary frame clock or target width")
    targets = np.zeros((len(times), 2), dtype=np.float32)
    valid = np.zeros((len(times), 2), dtype=bool)
    for interval in intervals:
        if len(interval) == 2:
            start, end = interval
            onset_is_phone_edge = offset_is_phone_edge = True
        elif len(interval) == 4:
            start, end, onset_is_phone_edge, offset_is_phone_edge = interval
        else:
            raise ValueError("Phone boundary intervals need 2 or 4 values")
        if not np.isfinite([start, end]).all() or end <= start:
            raise ValueError("Invalid phone boundary interval")
        start_seconds, end_seconds = start / sample_rate, end / sample_rate
        inside = (times >= start_seconds) & (times < end_seconds)
        # A real edge just outside a crop could influence nearby soft targets.
        # Ignore that channel near the cut; distant interiors remain negatives.
        valid[:, 0] |= (inside if onset_is_phone_edge is not None
                        else inside & (times >= start_seconds + 3 * sigma_seconds))
        valid[:, 1] |= (inside if offset_is_phone_edge is not None
                        else inside & (times < end_seconds - 3 * sigma_seconds))
        if onset_is_phone_edge:
            onset = np.exp(-0.5 * ((times[inside] - start_seconds) / sigma_seconds) ** 2)
            targets[inside, 0] = np.maximum(targets[inside, 0], onset.astype(np.float32))
        if offset_is_phone_edge:
            offset = np.exp(-0.5 * ((times[inside] - end_seconds) / sigma_seconds) ** 2)
            targets[inside, 1] = np.maximum(targets[inside, 1], offset.astype(np.float32))
    targets[~valid] = float(IGNORE)
    return targets


class PhoneTypeHead(nn.Module):
    """Shared temporal classifier on each side's projected ContentVec features."""

    def __init__(self, dimension):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.layers = nn.Sequential(
            nn.Conv1d(dimension, 64, 3, padding=1), nn.SiLU(), nn.Conv1d(64, 2, 1)
        )

    def forward(self, frames):
        return self.layers(self.norm(frames).T[None])[0].T


def classification_loss(logits, targets):
    """Equal weight per present class, so long vowels cannot dominate training."""
    targets = np.asarray(targets, dtype=np.int64)
    if targets.shape != (len(logits),) or logits.shape != (len(targets), 2):
        raise ValueError("Phone-type logits/targets shape mismatch")
    if not np.isin(targets, [IGNORE, 0, 1]).all():
        raise ValueError("Invalid phone-type target")
    groups = []
    for category in (0, 1):
        indices = np.flatnonzero(targets == category)
        if len(indices):
            ids = torch.as_tensor(indices, device=logits.device)
            wanted = torch.full((len(indices),), category, dtype=torch.long, device=logits.device)
            groups.append(F.cross_entropy(logits[ids], wanted))
    return torch.stack(groups).mean() if groups else logits.sum() * 0.0


class PhoneBoundaryHead(nn.Module):
    """Predict separate onset and offset evidence at each ContentVec frame."""

    architecture = "conv3"

    def __init__(self, dimension):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.layers = nn.Sequential(
            nn.Conv1d(dimension, 64, 3, padding=1), nn.SiLU(), nn.Conv1d(64, 2, 1)
        )

    def forward(self, frames):
        return self.layers(self.norm(frames).T[None])[0].T


class ResidualPhoneBoundaryHead(nn.Module):
    """Add 15-frame temporal context with three dilated residual blocks."""

    architecture = "residual"

    def __init__(self, dimension):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.input = nn.Conv1d(dimension, 64, 1)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(64, 64, 3, padding=dilation, dilation=dilation),
                nn.SiLU(), nn.Conv1d(64, 64, 1),
            )
            for dilation in (1, 2, 4)
        ])
        self.output = nn.Conv1d(64, 2, 1)

    def forward(self, frames):
        hidden = self.input(self.norm(frames).T[None])
        for block in self.blocks:
            hidden = F.silu(hidden + block(hidden))
        return self.output(hidden)[0].T


def phone_boundary_loss(logits, targets):
    """Balanced soft BCE on known phone intervals only."""
    targets = np.asarray(targets, dtype=np.float32)
    if targets.shape != tuple(logits.shape) or logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("Phone-boundary logits/targets shape mismatch")
    valid = targets != IGNORE
    if not np.isfinite(targets[valid]).all() or np.any((targets[valid] < 0) | (targets[valid] > 1)):
        raise ValueError("Phone-boundary targets must be finite and in [0, 1]")
    losses = []
    for edge in range(2):
        indices = np.flatnonzero(valid[:, edge])
        if not len(indices):
            continue
        target_values = targets[indices, edge]
        positive_mass = float(target_values.sum())
        negative_mass = max(0.0, len(target_values) - positive_mass)
        pos_weight = torch.tensor(
            min(20.0, max(1.0, negative_mass / max(positive_mass, 1e-6))),
            device=logits.device, dtype=logits.dtype,
        )
        index_tensor = torch.as_tensor(indices, device=logits.device)
        target_tensor = torch.as_tensor(target_values, device=logits.device, dtype=logits.dtype)
        losses.append(F.binary_cross_entropy_with_logits(
            logits[index_tensor, edge], target_tensor, pos_weight=pos_weight
        ))
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def deduplicate_boundary_events(events, minimum_distance_seconds=0.04):
    """Merge overlap-window copies of the same predicted event by their median time."""
    if (not math.isfinite(minimum_distance_seconds)
            or minimum_distance_seconds <= 0):
        raise ValueError("Boundary event distance must be positive and finite")
    ordered = sorted(float(event) for event in events)
    if not all(math.isfinite(event) for event in ordered):
        raise ValueError("Boundary events must be finite")
    clusters = []
    for event in ordered:
        if not clusters or event - clusters[-1][0] >= minimum_distance_seconds:
            clusters.append([event])
        else:
            clusters[-1].append(event)
    return [float(np.median(cluster)) for cluster in clusters]


def textgrid_phone_boundaries(path, language):
    """Read known phone spans and exact start/end times from a TextGrid."""
    import textgrid

    tier = textgrid.TextGrid.fromFile(str(path)).getFirst("phones")
    if tier is None:
        raise ValueError("TextGrid has no phones tier")
    labels = [item.mark for item in tier]
    language = resolve_phone_language(labels, language)
    intervals, ignored = [], set()
    for item in tier:
        label = item.mark.strip()
        if not is_boundary_phone(label):
            if label:
                ignored.add(label)
        elif item.maxTime > item.minTime:
            intervals.append([float(item.minTime), float(item.maxTime)])
    return intervals, sorted(ignored)


def boundary_event_metrics(predicted, reference, tolerance_seconds=0.03):
    """Maximum-cardinality one-to-one event matching within a timing tolerance."""
    predicted = sorted(float(value) for value in predicted)
    reference = sorted(float(value) for value in reference)
    if tolerance_seconds <= 0 or not math.isfinite(tolerance_seconds):
        raise ValueError("Boundary tolerance must be positive and finite")
    if not all(math.isfinite(value) for value in (*predicted, *reference)):
        raise ValueError("Boundary events must be finite")

    # Events are ordered on one time axis, so an optimal matching can be found
    # with a monotone dynamic program. Maximize the number of matches first;
    # among equally large matchings, minimize total timing error.
    matched = np.full((len(predicted) + 1, len(reference) + 1), -1, dtype=np.int32)
    cost = np.full((len(predicted) + 1, len(reference) + 1), np.inf, dtype=np.float64)
    matched[0, 0] = 0
    cost[0, 0] = 0.0

    def better(count, distance, old_count, old_distance):
        return (
            count > old_count
            or (count == old_count and distance < old_distance - 1e-12)
        )

    for i in range(len(predicted) + 1):
        for j in range(len(reference) + 1):
            if matched[i, j] < 0:
                continue
            count, distance = int(matched[i, j]), float(cost[i, j])
            if i < len(predicted) and better(
                count, distance, matched[i + 1, j], cost[i + 1, j]
            ):
                matched[i + 1, j], cost[i + 1, j] = count, distance
            if j < len(reference) and better(
                count, distance, matched[i, j + 1], cost[i, j + 1]
            ):
                matched[i, j + 1], cost[i, j + 1] = count, distance
            if i < len(predicted) and j < len(reference):
                error = abs(predicted[i] - reference[j])
                if error <= tolerance_seconds and better(
                    count + 1,
                    distance + error,
                    matched[i + 1, j + 1],
                    cost[i + 1, j + 1],
                ):
                    matched[i + 1, j + 1] = count + 1
                    cost[i + 1, j + 1] = distance + error
    true_positive = int(matched[-1, -1])
    return boundary_metrics_from_counts(
        true_positive, len(predicted) - true_positive, len(reference) - true_positive,
        tolerance_seconds,
    )


def boundary_metrics_from_counts(true_positive, false_positive, false_negative, tolerance_seconds):
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted_events": true_positive + false_positive,
        "reference_events": true_positive + false_negative,
        "tolerance_ms": tolerance_seconds * 1000.0,
    }


def boundary_pair_prior(teacher_probabilities, student_probabilities, weight):
    """Build a sparse soft reward for matched onset/onset and offset/offset frames."""
    teacher = np.asarray(teacher_probabilities, dtype=np.float32)
    student = np.asarray(student_probabilities, dtype=np.float32)
    if (teacher.ndim != 2 or student.ndim != 2
            or teacher.shape[1:] != (2,) or student.shape[1:] != (2,)):
        raise ValueError("Boundary probabilities must be frame-by-two arrays")
    if (not math.isfinite(weight) or not 0 <= weight <= 2
            or not np.isfinite(teacher).all() or not np.isfinite(student).all()
            or np.any((teacher < 0) | (teacher > 1))
            or np.any((student < 0) | (student > 1))):
        raise ValueError("Boundary guidance needs finite probabilities and weight in [0, 2]")
    same_edge = np.maximum(
        teacher[:, None, 0] * student[None, :, 0],
        teacher[:, None, 1] * student[None, :, 1],
    )
    return np.ascontiguousarray(weight * same_edge, dtype=np.float32)


def boundary_probability_peaks(times, probabilities, threshold=0.5, minimum_distance_seconds=0.04):
    """Simple temporal NMS so a single boundary peak is counted only once."""
    times = np.asarray(times, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if times.ndim != 1 or probabilities.shape != times.shape:
        raise ValueError("Boundary time/probability shapes differ")
    candidates = np.flatnonzero(probabilities >= threshold)
    candidates = [
        int(index) for index in candidates
        if (index == 0 or probabilities[index] >= probabilities[index - 1])
        and (index + 1 == len(times) or probabilities[index] >= probabilities[index + 1])
    ]
    selected = []
    for index in sorted(candidates, key=lambda value: probabilities[value], reverse=True):
        if all(abs(times[index] - times[other]) >= minimum_distance_seconds for other in selected):
            selected.append(index)
    return sorted(float(times[index]) for index in selected)


def textgrid_intervals(path, language):
    """Read the existing phones tier; output coarse intervals in seconds."""
    import textgrid

    tier = textgrid.TextGrid.fromFile(str(path)).getFirst("phones")
    if tier is None:
        raise ValueError("TextGrid has no phones tier")
    intervals, ignored = [], set()
    labels = [item.mark for item in tier]
    language = resolve_phone_language(labels, language)
    for item in tier:
        category = phone_type(item.mark, language)
        if category == IGNORE:
            ignored.add(item.mark)
        elif item.maxTime > item.minTime:
            intervals.append([category, item.minTime, item.maxTime])
    return intervals, sorted(ignored)


def confusion_report(probabilities, targets):
    targets = np.asarray(targets)
    predicted = np.asarray(probabilities).argmax(-1)
    matrix = np.zeros((2, 2), dtype=np.int64)
    valid = targets != IGNORE
    np.add.at(matrix, (targets[valid], predicted[valid]), 1)
    recalls = [float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else None for i in (0, 1)]
    present = [value for value in recalls if value is not None]
    return {
        "classes": list(CLASSES), "confusion_true_by_predicted": matrix.tolist(),
        "labelled_frames": int(valid.sum()), "ignored_frames": int((~valid).sum()),
        "recall": dict(zip(CLASSES, recalls)),
        "balanced_accuracy": float(np.mean(present)) if present else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict coarse phone types from audio with a trained AAFA head.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--side", choices=("teacher", "student"), default="student")
    parser.add_argument("--textgrid", type=Path, help="Optional phones-tier reference for evaluation")
    parser.add_argument("--language", choices=tuple(VOWELS), default="zh")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    from .inference_cli import runtime
    from .dataset import dump

    torch.set_num_threads(2)
    rt = runtime(args.checkpoint, args.device)
    if rt.model.phone_type_head is None:
        raise ValueError("Checkpoint has no trained phone-type head; fine-tune with --phone-type-weight first")
    features = rt.teacher({"path": args.audio})
    with torch.no_grad():
        probabilities = rt.model.phone_type_logits(features, args.side).softmax(-1).cpu().numpy()
    result = {
        "version": VERSION, "classes": list(CLASSES), "side": args.side,
        "times_seconds": features.t.tolist(), "probabilities": probabilities.tolist(),
        "scope": "Conditional vowel/consonant scores on speech; not a silence or missing-content detector",
    }
    if args.textgrid:
        intervals, ignored = textgrid_intervals(args.textgrid, args.language)
        result["evaluation"] = confusion_report(probabilities, frame_targets(features.t, intervals, 1.0))
        result["ignored_textgrid_labels"] = ignored
    dump(args.out, result)


if __name__ == "__main__":
    main()
