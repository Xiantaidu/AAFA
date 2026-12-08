"""Experimental note-group alignment using GAME boundaries and AAFA anchors.

GAME proposes acoustic note segments. Only accepted, bidirectional AAFA
anchors reward correspondence; pitch equality is deliberately not required.
Once a note group is paired, its interior receives a continuous time map.
"""
from __future__ import annotations

import math
import numpy as np


def _segments(notes):
    result = []
    for note in notes:
        start, end = float(note['start']), float(note['end'])
        if not math.isfinite(start + end) or end <= start:
            raise ValueError('GAME segments must have finite, positive durations')
        if result and start < result[-1]['end'] - 1e-6:
            raise ValueError('GAME segments must be ordered and nonoverlapping')
        result.append({**note, 'start': start, 'end': end})
    return result


def _anchors(axis):
    times = np.asarray(axis.t, dtype=float)
    source = np.asarray(axis.source, dtype=float)
    status = np.asarray(axis.status)
    evidence = np.asarray(axis.evidence, dtype=float)
    if times.ndim != 1 or any(values.shape != times.shape for values in (source, status, evidence)):
        raise ValueError('AAFA anchor arrays must have matching one-dimensional shapes')
    usable = (status == 1) & np.isfinite(times) & np.isfinite(source) & np.isfinite(evidence)
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.02
    return times[usable], source[usable], np.maximum(evidence[usable], 0), step


def match_note_groups(teacher_notes, student_notes, teacher_axis, student_axis,
                      *, maximum_group=3, maximum_stretch=4.0):
    """Pair monotone groups with insertions/deletions allowed between groups.

    A removed GAME boundary costs one feature frame of evidence. A group
    requires at least two accepted anchors on each recording axis. This is a
    bounded prototype, not a calibrated semantic omission detector.
    """
    if not isinstance(maximum_group, int) or maximum_group < 1:
        raise ValueError('Maximum group size must be a positive integer')
    if not math.isfinite(maximum_stretch) or maximum_stretch < 1:
        raise ValueError('Maximum stretch must be finite and at least one')
    teacher, student = _segments(teacher_notes), _segments(student_notes)
    ta, sa, wa, dt = _anchors(teacher_axis)
    sb, tb, wb, ds = _anchors(student_axis)
    boundary_cost = 0.5 * (dt + ds)
    n, m = len(teacher), len(student)
    value = np.full((n + 1, m + 1), -np.inf)
    back = {}
    value[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if not np.isfinite(value[i, j]):
                continue
            if i < n and value[i, j] > value[i + 1, j]:
                value[i + 1, j] = value[i, j]
                back[i + 1, j] = (i, j, None)
            if j < m and value[i, j] > value[i, j + 1]:
                value[i, j + 1] = value[i, j]
                back[i, j + 1] = (i, j, None)
            for da in range(1, min(maximum_group, n - i) + 1):
                a0, a1 = teacher[i]['start'], teacher[i + da - 1]['end']
                av = any(note.get('note_present', True) for note in teacher[i:i + da])
                ai = (ta >= a0) & (ta < a1)
                for db in range(1, min(maximum_group, m - j) + 1):
                    b0, b1 = student[j]['start'], student[j + db - 1]['end']
                    bv = any(note.get('note_present', True) for note in student[j:j + db])
                    if av != bv or not 1 / maximum_stretch <= (a1 - a0) / (b1 - b0) <= maximum_stretch:
                        continue
                    bi = (sb >= b0) & (sb < b1)
                    ag = ai & (sa >= b0) & (sa < b1)
                    bg = bi & (tb >= a0) & (tb < a1)
                    if ag.sum() < 2 or bg.sum() < 2:
                        continue
                    good = 0.5 * (dt * wa[ag].sum() + ds * wb[bg].sum())
                    bad = 0.5 * (dt * wa[ai & ~ag].sum() + ds * wb[bi & ~bg].sum())
                    score = good - bad - boundary_cost * (da + db - 2)
                    candidate = value[i, j] + score
                    if score <= 0 or candidate <= value[i + da, j + db]:
                        continue
                    pair = {'teacher_indices': [i, i + da], 'student_indices': [j, j + db],
                            'teacher_start': a0, 'teacher_end': a1,
                            'student_start': b0, 'student_end': b1,
                            'teacher_note_count': da, 'student_note_count': db,
                            'anchor_evidence_seconds': float(good),
                            'conflicting_evidence_seconds': float(bad),
                            'anchor_agreement': float(good / max(good + bad, 1e-12)),
                            'score': float(score)}
                    value[i + da, j + db] = candidate
                    back[i + da, j + db] = (i, j, pair)
    pairs = []
    cursor = (n, m)
    while cursor != (0, 0):
        i, j, pair = back[cursor]
        if pair is not None:
            pairs.append(pair)
        cursor = (i, j)
    pairs.reverse()
    return pairs


def continuous_regions(pairs):
    """Join adjacent paired notes into islands, avoiding fades at note borders."""
    regions = []
    for pair in pairs:
        ta = [pair['teacher_start'], pair['teacher_end']]
        sa = [pair['student_start'], pair['student_end']]
        if (regions and abs(regions[-1]['teacher_end'] - ta[0]) <= 1e-6
                and abs(regions[-1]['student_end'] - sa[0]) <= 1e-6):
            region = regions[-1]
            region['teacher_end'], region['student_end'] = ta[1], sa[1]
            region['teacher_anchors'].append(ta[1])
            region['student_anchors'].append(sa[1])
            region['quality'] = min(region['quality'], pair['anchor_agreement'])
            region['game_note_groups'].append(pair)
        else:
            regions.append({'teacher_start': ta[0], 'teacher_end': ta[1],
                            'student_start': sa[0], 'student_end': sa[1],
                            'teacher_anchors': ta, 'student_anchors': sa,
                            'mode': 'acoustic_fallback', 'status': 'unresolved',
                            'unsupported': False, 'quality': pair['anchor_agreement'],
                            'anchor_strategy': 'game_note_groups_with_aafa_correspondence',
                            'game_note_groups': [pair], 'bridged_gaps': []})
    return regions
