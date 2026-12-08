"""Window-shaped crops and timing distractors for paired AAFA training."""

from __future__ import annotations

import numpy as np
from .augmentation import VOWELS


def warp_student_timeline(
    wave, phone_samples, vowel_intervals, segments, rng, sample_rate
):
    """Stretch selected vowel nuclei and labelled pauses, updating B-side labels."""
    guard = round(0.018 * sample_rate)
    edits = []
    vowel_candidates = [
        (max(0, int(start)) + guard, min(len(wave), int(end)) - guard)
        for phone, _, _, start, end in vowel_intervals
        if phone in VOWELS and end - start >= 0.20 * sample_rate
    ]
    vowel_candidates = [span for span in vowel_candidates if span[1] - span[0] >= 0.12 * sample_rate]

    if vowel_candidates and rng.random() < 0.65:
        count = min(len(vowel_candidates), int(rng.integers(1, 4)))
        selected = rng.choice(len(vowel_candidates), size=count, replace=False)
        for index in np.atleast_1d(selected):
            start, end = vowel_candidates[int(index)]
            factor = float(rng.choice([0.72, 0.82, 0.88, 1.14, 1.24, 1.34]))
            edits.append((start, end, factor, "vowel"))

    pauses = [
        (max(0, int(start)), min(len(wave), int(end)))
        for phone, _, _, start, end in phone_samples
        if phone in {"SP", "AP"} and end - start >= 0.10 * sample_rate
    ]
    pauses = [span for span in pauses if span[1] - span[0] >= 0.08 * sample_rate]
    if pauses and rng.random() < 0.30:
        start, end = pauses[int(rng.integers(len(pauses)))]
        factor = float(rng.choice([0.55, 0.70, 1.30, 1.55]))
        edits.append((start, end, factor, "pause"))

    if not edits:
        return (
            wave,
            [segment.copy() for segment in segments],
            ("clean_timing",),
        )

    edits.sort(key=lambda item: (item[0], item[1]))
    nonoverlapping = []
    cursor = 0
    for edit in edits:
        if edit[0] >= cursor:
            nonoverlapping.append(edit)
            cursor = edit[1]
    if not nonoverlapping:
        return (
            wave,
            [segment.copy() for segment in segments],
            ("clean_timing",),
        )

    import librosa

    pieces = []
    cursor = 0
    mapped_edits = []
    new_cursor = 0
    for start, end, factor, kind in nonoverlapping:
        unchanged = wave[cursor:start]
        pieces.append(unchanged)
        new_cursor += len(unchanged)
        source = wave[start:end]
        target_length = max(1, round(len(source) * factor))
        if kind == "pause":
            source_positions = np.linspace(0, len(source) - 1, target_length)
            stretched = np.interp(
                source_positions,
                np.arange(len(source)),
                source,
            ).astype(np.float32)
        else:
            stretched = librosa.effects.time_stretch(
                source.astype(np.float32),
                rate=1.0 / factor,
                n_fft=512,
                hop_length=120,
            )
            if len(stretched) < target_length:
                stretched = np.pad(stretched, (0, target_length - len(stretched)))
            else:
                stretched = stretched[:target_length]
        pieces.append(stretched)
        mapped_edits.append((start, end, new_cursor, new_cursor + len(stretched)))
        new_cursor += len(stretched)
        cursor = end
    tail = wave[cursor:]
    pieces.append(tail)
    altered = np.concatenate(pieces).astype(np.float32, copy=False)

    def map_time(value):
        shift = 0
        for old_start, old_end, new_start, new_end in mapped_edits:
            if value < old_start:
                return value + shift
            if value <= old_end:
                ratio = (value - old_start) / max(1, old_end - old_start)
                return round(new_start + ratio * (new_end - new_start))
            # New edit coordinates already include all preceding duration changes.
            shift = new_end - old_end
        return value + shift

    mapped_segments = [
        [kind, a0, a1, map_time(b0), map_time(b1), index]
        for kind, a0, a1, b0, b1, index in segments
    ]
    tags = tuple(sorted({kind + "_time_warp" for _, _, _, kind in nonoverlapping}))
    if not np.isfinite(altered).all():
        raise ValueError("Nonfinite time-warped student audio")
    return altered, mapped_segments, tags


def _clip_unknown_segment(segment, crop_a, crop_b):
    kind, a0, a1, b0, b1, index = segment
    a0_clipped = int(np.clip(a0, crop_a[0], crop_a[1]))
    a1_clipped = int(np.clip(a1, crop_a[0], crop_a[1]))
    b0_clipped = int(np.clip(b0, crop_b[0], crop_b[1]))
    b1_clipped = int(np.clip(b1, crop_b[0], crop_b[1]))
    if a1_clipped <= a0_clipped and b1_clipped <= b0_clipped:
        return None
    return [
        kind,
        max(0, a0_clipped - crop_a[0]),
        max(0, a1_clipped - crop_a[0]),
        max(0, b0_clipped - crop_b[0]),
        max(0, b1_clipped - crop_b[0]),
        index,
    ]


def crop_pair_window(
    student_wave,
    segments,
    rng,
    sample_rate,
    teacher_frames,
    *,
    probability=0.55,
    context_seconds=0.75,
):
    """Sample a paired phone-aligned local crop and preserve its timeline labels."""
    voiced = [segment for segment in segments if segment[0] == "real_phone"]
    teacher_duration = teacher_frames / sample_rate
    if (
        len(voiced) < 4
        or teacher_duration <= 2.4
        or rng.random() >= probability
    ):
        return student_wave, segments, None, None, ("full_window",)

    target_duration = float(rng.uniform(2.2, min(8.0, teacher_duration)))
    first_index = int(rng.integers(len(voiced)))
    last_index = first_index
    while (
        last_index + 1 < len(voiced)
        and voiced[last_index][2] - voiced[first_index][1]
        < target_duration * sample_rate
    ):
        last_index += 1
    first, last = voiced[first_index], voiced[last_index]
    core_a = (first[1], last[2])
    core_b = (min(first[3], last[3]), max(first[4], last[4]))
    context = round(context_seconds * sample_rate)
    crop_a = (max(0, core_a[0] - context), min(teacher_frames, core_a[1] + context))
    crop_b = (max(0, core_b[0] - context), min(len(student_wave), core_b[1] + context))
    if crop_a[1] - crop_a[0] < round(1.0 * sample_rate) or crop_b[1] <= crop_b[0]:
        return student_wave, segments, None, None, ("full_window",)

    cropped_segments = []
    for segment in segments:
        kind, a0, a1, b0, b1, index = segment
        if kind == "unknown_gap":
            clipped = _clip_unknown_segment(segment, crop_a, crop_b)
            if clipped is not None:
                cropped_segments.append(clipped)
            continue
        if a1 <= a0 or b1 <= b0:
            continue
        low = max(
            0.0,
            (crop_a[0] - a0) / (a1 - a0),
            (crop_b[0] - b0) / (b1 - b0),
        )
        high = min(
            1.0,
            (crop_a[1] - a0) / (a1 - a0),
            (crop_b[1] - b0) / (b1 - b0),
        )
        if high <= low:
            continue
        clipped_a0 = round(a0 + low * (a1 - a0)) - crop_a[0]
        clipped_a1 = round(a0 + high * (a1 - a0)) - crop_a[0]
        clipped_b0 = round(b0 + low * (b1 - b0)) - crop_b[0]
        clipped_b1 = round(b0 + high * (b1 - b0)) - crop_b[0]
        if clipped_a1 > clipped_a0 and clipped_b1 > clipped_b0:
            cropped_segments.append(
                [kind, clipped_a0, clipped_a1, clipped_b0, clipped_b1, index]
            )

    waveform = student_wave[crop_b[0]:crop_b[1]].copy()
    return (
        waveform,
        cropped_segments,
        (crop_a[0] / sample_rate, crop_a[1] / sample_rate),
        crop_b,
        ("random_window",),
    )


def add_hard_negative_context(wave, segments, negative_wave, rng, sample_rate):
    if negative_wave is None:
        return wave, segments, ("no_hard_negative",)
    silence = np.zeros(round(float(rng.uniform(0.06, 0.24)) * sample_rate), dtype=np.float32)
    negative_wave = np.asarray(negative_wave, dtype=np.float32)
    if rng.random() < 0.5:
        offset = len(negative_wave) + len(silence)
        shifted = [
            [kind, a0, a1, b0 + offset, b1 + offset, index]
            for kind, a0, a1, b0, b1, index in segments
        ]
        return np.concatenate((negative_wave, silence, wave)), shifted, ("hard_negative_prefix",)
    return np.concatenate((wave, silence, negative_wave)), segments, ("hard_negative_suffix",)
