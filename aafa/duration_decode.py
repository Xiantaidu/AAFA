"""Segmental alignment with latent rate and explicit skip-duration distributions."""

from dataclasses import dataclass
import math

import numpy as np
from numba import njit

from .partial_audio import EXT, OPEN, _axis


@dataclass(frozen=True)
class DurationCosts:
    gap_open: float = OPEN
    gap_extend: float = EXT
    rate: float = 0.4
    rate_change: float = 3.0
    support: float = 0.0
    boundary: float = 1.0
    gap_duration: float = 0.0
    gap_log_mean: float = 3.0
    gap_log_std: float = 0.5
    outlier_probability: float = 0.0


@njit(cache=True)
def _match_evidence(z, probability):
    """Likelihood-ratio mixture with an uninformative acoustic observation.

    Its neutral observation has likelihood ratio one. Confidence still uses
    the original evidence; this mixture only changes the global path search.
    """
    if probability == 0:
        return z
    out = np.empty_like(z)
    signal, noise = np.log1p(-probability), np.log(probability)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            out[i, j] = np.logaddexp(signal + z[i, j], noise)
    return out


def rate_steps(maximum_stretch=4.0):
    """Rational speed resolution, symmetric on the two recording axes."""
    steps = {(a, b) for a in range(1, 5) for b in range(1, 5)
             if math.gcd(a, b) == 1}
    steps.update(((7, 8), (8, 7)))
    steps = sorted((a, b) for a, b in steps
                   if 1 / maximum_stretch <= b / a <= maximum_stretch)
    steps.sort(key=lambda pair: pair[1] / pair[0])
    return np.asarray(steps, dtype=np.int64)


@njit(cache=True)
def _segment_score(z, i, j, da, db):
    """Symmetric frame-center quadrature over a straight matched segment."""
    value = 0.0
    for a in range(da):
        position = (a + 0.5) * db / da - 0.5
        position = min(db - 1.0, max(0.0, position))
        lo = int(position)
        hi = min(db - 1, lo + 1)
        fraction = position - lo
        value += 0.5 * (z[i + a, j + lo] * (1 - fraction)
                        + z[i + a, j + hi] * fraction)
    for b in range(db):
        position = (b + 0.5) * da / db - 0.5
        position = min(da - 1.0, max(0.0, position))
        lo = int(position)
        hi = min(da - 1, lo + 1)
        fraction = position - lo
        value += 0.5 * (z[i + lo, j + b] * (1 - fraction)
                        + z[i + hi, j + b] * fraction)
    return value


@njit(cache=True)
def _rate_transform(values, logs, penalty):
    """Exact max-plus transform for an absolute log-speed change penalty."""
    out = values.copy()
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] - penalty * (logs[k] - logs[k - 1]))
    for k in range(len(out) - 2, -1, -1):
        out[k] = max(out[k], out[k + 1] - penalty * (logs[k + 1] - logs[k]))
    return out


@njit(cache=True)
def _duration_lattice(z, steps, gap_open, gap_extend, rate_cost, change_cost,
                      support_cost=0.0, boundary_cost=0.0, duration_cost=0.0,
                      log_mean=3.0, log_std=0.5, outlier_probability=0.0,
                      teacher_head=None, student_head=None):
    z = _match_evidence(z, outlier_probability)
    n, m = z.shape
    count = len(steps)
    negative = np.float32(-1e20)
    teacher_gap = np.zeros(n, np.float32)
    student_gap = np.zeros(m, np.float32)
    teacher_boundary = np.zeros(n + 1, np.float32)
    student_boundary = np.zeros(m + 1, np.float32)
    for transposed in range(2):
        features = z.T if transposed else z
        novelty = np.zeros(len(features) + 1, np.float32)
        scale = 0.0
        for index in range(1, len(features)):
            novelty[index] = np.sqrt(np.mean((features[index] - features[index - 1]) ** 2))
            scale += novelty[index]
        scale /= max(1, len(features) - 1)
        for index in range(1, len(features)):
            value = boundary_cost * np.log1p(scale / max(float(novelty[index]), 1e-7))
            if transposed:
                student_boundary[index] = value
            else:
                teacher_boundary[index] = value
    if teacher_head is not None:
        for index in range(n):
            teacher_gap[index] = support_cost * teacher_head[index]
    if student_head is not None:
        for index in range(m):
            student_gap[index] = support_cost * student_head[index]
    logs = np.log(steps[:, 1] / steps[:, 0])
    duration_penalty = np.zeros(max(n, m) + 1, np.float32)
    for length in range(1, len(duration_penalty)):
        delta = np.log(length) - (log_mean - log_std ** 2)
        duration_penalty[length] = duration_cost * delta ** 2 / (2 * log_std ** 2)
    teacher_sum = np.zeros(n + 1, np.float64)
    student_sum = np.zeros(m + 1, np.float64)
    for index in range(n):
        teacher_sum[index + 1] = teacher_sum[index] + teacher_gap[index]
    for index in range(m):
        student_sum[index + 1] = student_sum[index] + student_gap[index]
    # Matching states remember the last rate. Gap states explicitly consume
    # material on only one side, and are distinct from temporal stretching.
    forward = np.full((count + 2, n + 1, m + 1), negative, np.float32)
    incoming = np.full((count, n + 1, m + 1), negative, np.float32)
    pointer = np.zeros((count + 2, n + 1, m + 1), np.uint8)
    emissions = np.full((count, n + 1, m + 1), negative, np.float32)
    match_best = np.full((n + 1, m + 1), negative, np.float32)
    match_state = np.zeros((n + 1, m + 1), np.uint8)
    gap_length = np.zeros((2, n + 1, m + 1), np.int32)
    forward[:count, 0, 0] = 0
    incoming[:, 0, 0] = 0
    match_best[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            if i:
                best = negative
                back = 0
                chosen_length = 0
                for length in range(1, i + 1):
                    start = i - length
                    parent = match_best[start, j]
                    parent_state = match_state[start, j]
                    other = forward[count + 1, start, j] - student_boundary[j]
                    if other > parent:
                        parent, parent_state = other, count + 1
                    cost = (gap_open + gap_extend * (length - 1) + duration_penalty[length]
                            + teacher_boundary[start] + teacher_sum[i] - teacher_sum[start])
                    value = parent - cost
                    if value > best:
                        best, back, chosen_length = value, parent_state, length
                forward[count, i, j], pointer[count, i, j] = best, back
                gap_length[0, i, j] = chosen_length
            if j:
                best = negative
                back = 0
                chosen_length = 0
                for length in range(1, j + 1):
                    start = j - length
                    parent = match_best[i, start]
                    parent_state = match_state[i, start]
                    other = forward[count, i, start] - teacher_boundary[i]
                    if other > parent:
                        parent, parent_state = other, count
                    cost = (gap_open + gap_extend * (length - 1) + duration_penalty[length]
                            + student_boundary[start] + student_sum[j] - student_sum[start])
                    value = parent - cost
                    if value > best:
                        best, back, chosen_length = value, parent_state, length
                forward[count + 1, i, j], pointer[count + 1, i, j] = best, back
                gap_length[1, i, j] = chosen_length
            for k in range(count):
                da, db = steps[k]
                if i < da or j < db:
                    continue
                emission = (_segment_score(z, i - da, j - db, da, db)
                            - rate_cost * (da + db) * 0.5 * logs[k] ** 2)
                emissions[k, i, j] = emission
                forward[k, i, j] = incoming[k, i - da, j - db] + emission
            best = int(np.argmax(forward[:count, i, j]))
            match_state[i, j] = best
            match_best[i, j] = forward[best, i, j]
            transformed = _rate_transform(forward[:count, i, j], logs, change_cost)
            gap = max(forward[count, i, j] - teacher_boundary[i],
                      forward[count + 1, i, j] - student_boundary[j])
            incoming[:, i, j] = np.maximum(transformed, gap)

    final = int(np.argmax(forward[:, n, m]))
    best_score = forward[final, n, m]
    a = np.full(n, -1.0, np.float32)
    b = np.full(m, -1.0, np.float32)
    i, j, state = n, m, final
    while i or j:
        if state == count:
            length = gap_length[0, i, j]
            state = int(pointer[state, i, j])
            i -= length
        elif state == count + 1:
            length = gap_length[1, i, j]
            state = int(pointer[state, i, j])
            j -= length
        else:
            da, db = steps[state]
            for q in range(da):
                a[i - da + q] = min(m - 1.0, max(0.0, j - db + (q + 0.5) * db / da - 0.5))
            for q in range(db):
                b[j - db + q] = min(n - 1.0, max(0.0, i - da + (q + 0.5) * da / db - 0.5))
            i, j = i - da, j - db
            best = negative
            back = 0
            for previous in range(count + 2):
                penalty = change_cost * abs(logs[state] - logs[previous]) if previous < count else 0.0
                if previous == count:
                    penalty += teacher_boundary[i]
                if previous == count + 1:
                    penalty += student_boundary[j]
                value = forward[previous, i, j] - penalty
                if value > best:
                    best, back = value, previous
            state = back

    # Arbitrary-length skips require all future rows. Max-marginals retain
    # ambiguity between competing global paths, including repeated phrases.
    ring = n + 1
    backward = np.full((count + 2, ring, m + 1), negative, np.float32)
    via = np.full((n, m), negative, np.float32)
    for i in range(n, -1, -1):
        row = i % ring
        backward[:, row, :] = negative
        for j in range(m, -1, -1):
            if i == n and j == m:
                backward[:, row, j] = 0
            else:
                future_matches = np.full(count, negative, np.float32)
                for k in range(count):
                    da, db = steps[k]
                    if i + da <= n and j + db <= m:
                        future_matches[k] = (emissions[k, i + da, j + db]
                                             + backward[k, (i + da) % ring, j + db])
                transformed = _rate_transform(future_matches, logs, change_cost)
                deletion = negative
                insertion = negative
                for length in range(1, n - i + 1):
                    cost = (gap_open + gap_extend * (length - 1) + duration_penalty[length]
                            + teacher_boundary[i] + teacher_sum[i + length] - teacher_sum[i])
                    deletion = max(deletion, backward[count, i + length, j] - cost)
                for length in range(1, m - j + 1):
                    cost = (gap_open + gap_extend * (length - 1) + duration_penalty[length]
                            + student_boundary[j] + student_sum[j + length] - student_sum[j])
                    insertion = max(insertion, backward[count + 1, row, j + length] - cost)
                for k in range(count):
                    backward[k, row, j] = max(transformed[k], deletion, insertion)
                match = np.max(future_matches)
                backward[count, row, j] = max(
                    match, insertion) - teacher_boundary[i]
                backward[count + 1, row, j] = max(
                    match, deletion) - student_boundary[j]
            for k in range(count):
                da, db = steps[k]
                if i < da or j < db:
                    continue
                total = forward[k, i, j] + backward[k, row, j]
                for q in range(da):
                    position = min(db - 1.0, max(0.0, (q + 0.5) * db / da - 0.5))
                    column = j - db + int(np.rint(position))
                    via[i - da + q, column] = max(via[i - da + q, column], total)
                for q in range(db):
                    position = min(da - 1.0, max(0.0, (q + 0.5) * da / db - 0.5))
                    line = i - da + int(np.rint(position))
                    via[line, j - db + q] = max(via[line, j - db + q], total)
    return a, b, via, best_score


def decode_duration(evidence, teacher_times, student_times, *, costs=DurationCosts(), maximum_stretch=4.0,
                    support=None):
    z = np.ascontiguousarray(evidence, dtype=np.float32)
    t, u = np.asarray(teacher_times), np.asarray(student_times)
    if t.ndim != 1 or u.ndim != 1:
        raise ValueError("Frame times must be one-dimensional")
    if z.shape != (len(t), len(u)) or min(z.shape) < 1 or not np.isfinite(z).all():
        raise ValueError("Invalid acoustic evidence")
    if (not np.isfinite(t).all() or not np.isfinite(u).all()
            or np.any(np.diff(t) <= 0) or np.any(np.diff(u) <= 0)):
        raise ValueError("Frame times must be finite and strictly increasing")
    frame_steps = [np.diff(axis) for axis in (t, u) if len(axis) > 1]
    if frame_steps:
        step = frame_steps[0][0]
        if any(not np.allclose(deltas, step, rtol=1e-4, atol=1e-8) for deltas in frame_steps):
            raise ValueError("Duration decoding requires equal, uniform frame clocks")
    if not math.isfinite(maximum_stretch) or maximum_stretch < 1:
        raise ValueError("Maximum stretch must be finite and at least one")
    if any(not math.isfinite(value) or value < 0 for value in vars(costs).values()):
        raise ValueError("Duration costs must be finite and nonnegative")
    if costs.gap_log_std <= 0:
        raise ValueError("Gap duration log standard deviation must be positive")
    if costs.outlier_probability >= 1:
        raise ValueError("Acoustic outlier probability must be less than one")
    teacher_head = student_head = None
    if support is not None:
        teacher_head, student_head = (np.ascontiguousarray(head, dtype=np.float32) for head in support)
        if (teacher_head.shape != t.shape or student_head.shape != u.shape
                or not np.isfinite(teacher_head).all() or not np.isfinite(student_head).all()):
            raise ValueError("Support heads must be finite and match both frame axes")
    a, b, via, best = _duration_lattice(z, rate_steps(maximum_stretch),
                                       costs.gap_open, costs.gap_extend,
                                       costs.rate, costs.rate_change, costs.support, costs.boundary,
                                       costs.gap_duration, costs.gap_log_mean, costs.gap_log_std,
                                       costs.outlier_probability,
                                       teacher_head, student_head)
    ax = _axis(a, b, t, u, via, best, z)
    bx = _axis(b, a, u, t, via.T, best, z.T)
    for axis, opposite, raw in ((ax, bx, a), (bx, ax, b)):
        indices = np.flatnonzero(axis.status == 1)
        bad = indices[opposite.status[np.rint(raw[indices]).astype(int)] != 1]
        axis.status[bad] = 2
        axis.run[bad] = -1
        start = np.r_[True, np.diff(axis.run) != 0]
        axis.run = np.where(axis.run >= 0, np.cumsum(start), -1)
    ax.decoder = bx.decoder = "duration"
    for axis, raw, other in ((ax, a, b), (bx, b, a)):
        path_run = np.full(len(raw), -1, dtype=np.int32)
        skipped = np.cumsum(other < 0)
        previous = -2
        previous_column = 0
        group = -1
        for index in np.flatnonzero(raw >= 0):
            column = int(np.clip(np.rint(raw[index]), 0, len(other) - 1))
            if index != previous + 1 or skipped[column] != skipped[previous_column]:
                group += 1
            path_run[index] = group
            previous, previous_column = index, column
        axis.path_run = path_run
    return ax, bx
