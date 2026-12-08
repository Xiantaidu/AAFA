"""Experimental audio-only segmentation, block matching, then local time refinement.

No frame alignment or reference annotations are used to select block pairs.
Predicted phone edges propose blocks; monotone sequence matching can merge up to
three adjacent blocks or leave them unmatched. Local frame scores are consulted
only after block correspondence has been selected.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math

import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter1d

from .phone_types import boundary_probability_peaks

VERSION = 'predicted-phone-blocks-v1'


@dataclass(frozen=True)
class BlockSettings:
    boundary_threshold: float = .5
    minimum_block_seconds: float = .04
    edge_join_seconds: float = .03
    activity_floor_db: float = -45.
    maximum_group: int = 3
    maximum_merge_gap_seconds: float = .08
    maximum_group_seconds: float = 8.
    maximum_stretch: float = 4.
    minimum_similarity: float = .55
    merge_cost: float = .06
    minimum_refinement_support: float = .55

    def validate(self):
        if not all(math.isfinite(value) for value in asdict(self).values()):
            raise ValueError('Block settings must be finite')
        if not 0 < self.boundary_threshold < 1 or not 0 < self.minimum_similarity < 1:
            raise ValueError('Boundary threshold and minimum similarity must be in (0, 1)')
        if not 0 <= self.minimum_refinement_support <= 1:
            raise ValueError('Minimum support must be in [0, 1]')
        if not isinstance(self.maximum_group, int) or not 1 <= self.maximum_group <= 3:
            raise ValueError('Maximum group must be an integer from 1 to 3')
        if (self.minimum_block_seconds <= 0 or self.edge_join_seconds < 0
                or self.maximum_merge_gap_seconds < 0 or self.maximum_group_seconds <= 0
                or self.maximum_stretch < 1 or self.merge_cost < 0 or self.activity_floor_db >= 0):
            raise ValueError('Invalid block duration, stretch, merge cost, or activity floor')


def frame_energy(waveform, sr, times):
    wave = np.asarray(waveform, dtype=np.float64)
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
        raise ValueError('Audio must be nonempty finite mono')
    cumsum = np.r_[0., np.cumsum(wave * wave)]
    lo = np.clip(np.floor((times - .015) * sr).astype(int), 0, len(wave))
    hi = np.clip(np.ceil((times + .015) * sr).astype(int), 0, len(wave))
    return np.sqrt((cumsum[hi] - cumsum[lo]) / np.maximum(1, hi - lo))


def segment_blocks(times, probabilities, energy, duration, settings=BlockSettings()):
    settings.validate()
    times, probabilities, energy = map(np.asarray, (times, probabilities, energy))
    if (times.ndim != 1 or probabilities.shape != (len(times), 2) or energy.shape != times.shape
            or not np.isfinite(times).all() or not np.isfinite(probabilities).all()
            or not np.isfinite(energy).all() or np.any(np.diff(times) <= 0)
            or np.any((probabilities < 0) | (probabilities > 1)) or np.any(energy < 0)
            or not math.isfinite(duration) or duration <= 0):
        raise ValueError('Invalid boundary predictions or frame clock')
    if not len(times) or energy.max(initial=0) < 1e-6:
        return []
    step = float(np.median(np.diff(times))) if len(times) > 1 else .02
    threshold = max(1e-6, float(energy.max()) * 10 ** (settings.activity_floor_db / 20))
    active = energy >= threshold
    # Close brief low-energy dips, but preserve longer silent intervals.
    inactive_edges = np.diff(np.pad((~active).astype(np.int8), (1, 1)))
    for lo, hi in zip(np.flatnonzero(inactive_edges == 1), np.flatnonzero(inactive_edges == -1)):
        if lo > 0 and hi < len(active) and (hi - lo) * step <= .10:
            active[lo:hi] = True
    peaks = [boundary_probability_peaks(times, probabilities[:, k],
        threshold=settings.boundary_threshold, minimum_distance_seconds=settings.minimum_block_seconds)
        for k in (0, 1)]
    events = []
    for channel, values in enumerate(peaks):
        for time in values:
            index = int(np.argmin(np.abs(times - time)))
            events.append({'time': float(time), 'confidence': float(probabilities[index, channel]),
                           'onset': channel == 0, 'offset': channel == 1, 'activity_edge': False})
    events.sort(key=lambda event: event['time'])
    merged = []
    for event in events:
        if merged and event['time'] - merged[-1]['first_time'] <= settings.edge_join_seconds:
            prev = merged[-1]
            if event['confidence'] > prev['confidence']:
                prev['time'], prev['confidence'] = event['time'], event['confidence']
            prev['onset'] |= event['onset']
            prev['offset'] |= event['offset']
        else:
            merged.append({**event, 'first_time': event['time']})
    edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    blocks = []
    for first, last in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        lo, hi = max(0., times[first] - step / 2), min(duration, times[last - 1] + step / 2)
        if hi - lo < settings.minimum_block_seconds:
            continue
        points = [dict(time=float(lo), confidence=0., onset=True, offset=False, activity_edge=True)]
        points += [e.copy() for e in merged if lo + .5 * step < e['time'] < hi - .5 * step]
        points += [dict(time=float(hi), confidence=0., onset=False, offset=True, activity_edge=True)]
        for left, right in zip(points, points[1:]):
            start, stop = left['time'], right['time']
            if stop - start < settings.minimum_block_seconds - 1e-7:
                continue
            # Offset-only to onset-only is a predicted inter-phone gap.
            if left['offset'] and not left['onset'] and right['onset'] and not right['offset']:
                continue
            inside = (times >= start) & (times < stop)
            if not inside.any() or np.mean(active[inside]) < .5:
                continue
            blocks.append({'start': float(start), 'end': float(stop),
                'start_confidence': left['confidence'], 'end_confidence': right['confidence'],
                'uncertain_start': bool(left['activity_edge'] or not left['onset']),
                'uncertain_end': bool(right['activity_edge'] or not right['offset']),
                'frame_start': int(np.searchsorted(times, start)),
                'frame_end': int(np.searchsorted(times, stop)), 'activity_span': [float(lo), float(hi)]})
    return blocks


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def group_descriptors(features, times, blocks, settings=BlockSettings(), bins=5):
    """Temporal pooled ContentVec plus 150-ms neighboring context, no paired path."""
    x = np.asarray(features, dtype=np.float32)
    centered = normalize(x - .75 * x.mean(axis=0, keepdims=True))
    n, k, dim = len(blocks), settings.maximum_group, x.shape[1]
    desc = np.zeros((k, n, bins, dim), np.float32)
    context = np.zeros((k, n, 2, dim), np.float32)
    duration = np.zeros((k, n), np.float32)
    merge_confidence = np.zeros((k, n), np.float32)
    valid = np.zeros((k, n), bool)
    for count in range(1, k + 1):
        for i in range(n - count + 1):
            group = blocks[i:i + count]
            if any(b['start'] - a['end'] > settings.maximum_merge_gap_seconds
                   for a, b in zip(group, group[1:])):
                continue
            start, end = group[0]['start'], group[-1]['end']
            if end - start > settings.maximum_group_seconds:
                continue
            edges = np.linspace(start, end, bins + 1)
            for b in range(bins):
                lo, hi = np.searchsorted(times, edges[b:b + 2])
                if hi > lo:
                    vector = centered[lo:hi].mean(axis=0)
                else:
                    index = int(np.argmin(np.abs(times - (edges[b] + edges[b + 1]) * .5)))
                    vector = centered[index]
                desc[count - 1, i, b] = normalize(vector)
            for side, (lo, hi) in enumerate(((start - .15, start), (end, end + .15))):
                a, b = np.searchsorted(times, (lo, hi))
                if b > a:
                    context[count - 1, i, side] = normalize(centered[a:b].mean(axis=0))
            duration[count - 1, i] = end - start
            merge_confidence[count - 1, i] = sum(
                .5 * (a['end_confidence'] + b['start_confidence']) for a, b in zip(group, group[1:]))
            valid[count - 1, i] = True
    return desc, context, duration, merge_confidence, valid


def group_rewards(teacher, student, settings=BlockSettings()):
    da, ca, ta, ma, va = teacher
    db, cb, tb, mb, vb = student
    k, n, bins, dim = da.shape
    m = db.shape[1]
    sim = np.einsum('kibd,ljbd->klij', da, db, optimize=True) / bins
    context = np.einsum('kibd,ljbd->klij', ca, cb, optimize=True) / 2
    similarities = .9 * sim + .1 * context
    ratio = ta[:, None, :, None] / np.maximum(tb[None, :, None, :], 1e-8)
    allowed = (va[:, None, :, None] & vb[None, :, None, :]
               & (ratio >= 1 / settings.maximum_stretch) & (ratio <= settings.maximum_stretch))
    # Relative competition is calculated on single blocks; group reward uses the
    # same acoustic scale and pays for suppressing predicted internal edges.
    single = np.where(allowed[0, 0], similarities[0, 0], -1.)
    row_best = single.max(axis=1, initial=-1.)
    col_best = single.max(axis=0, initial=-1.)
    contrast = similarities - .5 * (row_best[None, None, :, None] + col_best[None, None, None, :])
    evidence = 4 * (similarities - settings.minimum_similarity) + 2 * np.minimum(contrast, 0.)
    evidence -= .08 * np.abs(np.log(np.maximum(ratio, 1e-8)))
    mass = np.sqrt(ta[:, None, :, None] * tb[None, :, None, :])
    rewards = evidence * mass - settings.merge_cost * (ma[:, None, :, None] + mb[None, :, None, :])
    allowed &= (similarities >= settings.minimum_similarity) & (rewards > 0)
    return np.ascontiguousarray(np.where(allowed, rewards, -1e10), dtype=np.float32), similarities


@njit(cache=True)
def _sequence_dp(rewards):
    k, _, n, m = rewards.shape
    best = np.zeros((n + 1, m + 1), np.float64)
    take_a = np.zeros((n + 1, m + 1), np.int8)
    take_b = np.zeros((n + 1, m + 1), np.int8)
    for i in range(n + 1):
        for j in range(m + 1):
            if i > 0:
                best[i, j], take_a[i, j] = best[i - 1, j], 1
            if j > 0 and (i == 0 or best[i, j - 1] > best[i, j]):
                best[i, j], take_a[i, j], take_b[i, j] = best[i, j - 1], 0, 1
            for a in range(1, min(k, i) + 1):
                for b in range(1, min(k, j) + 1):
                    score = best[i - a, j - b] + rewards[a - 1, b - 1, i - a, j - b]
                    if score > best[i, j]:
                        best[i, j], take_a[i, j], take_b[i, j] = score, a, b
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        a, b = int(take_a[i, j]), int(take_b[i, j])
        if a > 0 and b > 0:
            pairs.append((i - a, j - b, a, b))
        i, j = i - a, j - b
    return pairs[::-1], best[n, m]


def match_blocks(teacher_features, teacher_times, teacher_blocks, student_features, student_times, student_blocks,
                 settings=BlockSettings()):
    settings.validate()
    if not teacher_blocks or not student_blocks:
        return [], {'sequence_score': 0.}
    teacher = group_descriptors(teacher_features, teacher_times, teacher_blocks, settings)
    student = group_descriptors(student_features, student_times, student_blocks, settings)
    rewards, similarity = group_rewards(teacher, student, settings)
    path, score = _sequence_dp(rewards)
    pairs = []
    for i, j, a, b in path:
        pairs.append({'teacher_indices': [i, i + a], 'student_indices': [j, j + b],
            'teacher_start': teacher_blocks[i]['start'], 'teacher_end': teacher_blocks[i + a - 1]['end'],
            'student_start': student_blocks[j]['start'], 'student_end': student_blocks[j + b - 1]['end'],
            'descriptor_similarity': float(similarity[a - 1, b - 1, i, j]),
            'block_score': float(rewards[a - 1, b - 1, i, j])})
    return pairs, {'sequence_score': float(score), 'candidate_pairs': int((rewards > 0).sum())}


@njit(cache=True)
def _local_dtw(z):
    """Endpoint-constrained within-block path; no deletions or external matches."""
    n, m = z.shape
    values = np.full((n + 1, m + 1), -1e20, np.float64)
    back = np.zeros((n, m), np.int8)
    values[0, 0] = 0.
    for i in range(n):
        for j in range(m):
            gain = 1. / (1. + np.exp(-min(30., max(-30., z[i, j]))))
            best, direction = values[i, j] + gain, 0
            # Extension has a per-frame cost; it never earns additional match
            # evidence just by taking a longer staircase path.
            if values[i, j + 1] - .15 > best:
                best, direction = values[i, j + 1] - .15, 1
            if values[i + 1, j] - .15 > best:
                best, direction = values[i + 1, j] - .15, 2
            values[i + 1, j + 1], back[i, j] = best, direction
    pairs = []
    i, j = n - 1, m - 1
    while i >= 0 and j >= 0:
        pairs.append((i, j))
        direction = back[i, j]
        if direction == 0:
            i, j = i - 1, j - 1
        elif direction == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def refine_anchors(z, teacher_times, student_times, spans, maximum_stretch=4.):
    a0, a1, b0, b1 = spans
    z = np.asarray(z, dtype=np.float32)
    if z.shape != (len(teacher_times), len(student_times)) or not z.size or not np.isfinite(z).all():
        raise ValueError('Invalid within-block scores')
    if not 1 / maximum_stretch <= (b1 - b0) / (a1 - a0) <= maximum_stretch:
        raise ValueError('Block durations exceed stretch bound')
    path = _local_dtw(z)
    buckets = [[] for _ in teacher_times]
    reverse = [[] for _ in student_times]
    for i, j in path:
        buckets[i].append(j)
        reverse[j].append(i)
    support = min(np.mean([max(z[i, js]) >= -.7 for i, js in enumerate(buckets)]),
                  np.mean([max(z[ii, j]) >= -.7 for j, ii in enumerate(reverse)]))
    probability = np.mean([1 / (1 + np.exp(-np.clip(z[i, j], -30, 30))) for i, j in path])
    raw = np.array([np.median(student_times[js]) for js in buckets])
    raw = uniform_filter1d(raw, size=min(5, len(raw)), mode='nearest')
    interior = np.arange(a0 + .06, a1 - .025, .06)
    at = np.r_[a0, interior, a1]
    linear = b0 + (at - a0) / (a1 - a0) * (b1 - b0)
    desired = .8 * np.interp(at, teacher_times, raw) + .2 * linear
    bt = [b0]
    for index in range(1, len(at) - 1):
        dt, remaining = at[index] - at[index - 1], a1 - at[index]
        lo = max(bt[-1] + dt / maximum_stretch, b1 - maximum_stretch * remaining)
        hi = min(bt[-1] + dt * maximum_stretch, b1 - remaining / maximum_stretch)
        bt.append(float(np.clip(desired[index], lo, hi)))
    bt.append(b1)
    return at.tolist(), bt, float(support), float(probability)


def continuous_regions(pairs):
    regions = []
    for pair in pairs:
        if not pair.get('accepted', False):
            continue
        at, bt = pair['teacher_anchors'], pair['student_anchors']
        # Never connect an omitted block or silence gap on either recording.
        adjacent = (regions and abs(regions[-1]['teacher_end'] - at[0]) < 1e-7
                    and abs(regions[-1]['student_end'] - bt[0]) < 1e-7
                    and regions[-1]['block_pairs'][-1]['teacher_indices'][1] == pair['teacher_indices'][0]
                    and regions[-1]['block_pairs'][-1]['student_indices'][1] == pair['student_indices'][0])
        if adjacent:
            region = regions[-1]
            region['teacher_anchors'].extend(at[1:])
            region['student_anchors'].extend(bt[1:])
            region['teacher_end'], region['student_end'] = at[-1], bt[-1]
            region['block_pairs'].append(pair)
            region['quality'] = min(region['quality'], pair['quality'])
        else:
            regions.append({'teacher_start': at[0], 'teacher_end': at[-1],
                'student_start': bt[0], 'student_end': bt[-1],
                'teacher_anchors': list(at), 'student_anchors': list(bt),
                'mode': 'acoustic_fallback', 'status': 'unresolved', 'unsupported': False,
                'quality': pair['quality'], 'anchor_strategy': VERSION, 'block_pairs': [pair],
                'bridged_gaps': [], 'bridged_teacher_seconds': 0.})
        regions[-1]['stretch_ratio'] = ((regions[-1]['teacher_end'] - regions[-1]['teacher_start']) /
                                         (regions[-1]['student_end'] - regions[-1]['student_start']))
    return regions
