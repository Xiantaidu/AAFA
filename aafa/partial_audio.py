"""Partial monotone audio alignment. No text, phoneme recognizer or reference timing at inference."""

from dataclasses import dataclass
import numpy as np
from numba import njit
from .alignment import cosine

# Costs are in units of learned acoustic evidence, not seconds or probabilities.
OPEN = 3.4
EXT = 0.32
STRETCH = 0.48
MARGIN = 1.2


@njit(cache=True)
def _lattice(z, op, ext, stretch):
    n, m = z.shape
    neg = np.float32(-1e20)
    f = np.full((3, n + 1, m + 1), neg, np.float32)
    f[0, 0, 0] = 0
    v = np.full((n + 1, m + 1), neg, np.float32)
    state = np.zeros((n + 1, m + 1), np.uint8)
    v[0, 0] = 0
    ptr = np.zeros((3, n + 1, m + 1), np.uint8)
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            if i and j:
                best = v[i - 1, j - 1] + z[i - 1, j - 1]
                back = state[i - 1, j - 1]
                if i >= 2:
                    val = (
                        v[i - 2, j - 1]
                        + 0.75 * (z[i - 2, j - 1] + z[i - 1, j - 1])
                        - stretch
                    )
                    if val > best:
                        best = val
                        back = 3 + state[i - 2, j - 1]
                if j >= 2:
                    val = (
                        v[i - 1, j - 2]
                        + 0.75 * (z[i - 1, j - 2] + z[i - 1, j - 1])
                        - stretch
                    )
                    if val > best:
                        best = val
                        back = 6 + state[i - 1, j - 2]
                f[0, i, j] = best
                ptr[0, i, j] = back
            if i:
                best = v[i - 1, j] - op
                back = state[i - 1, j]
                val = f[1, i - 1, j] - ext
                if val >= best:
                    best = val
                    back = 1
                f[1, i, j] = best
                ptr[1, i, j] = back
            if j:
                best = v[i, j - 1] - op
                back = state[i, j - 1]
                val = f[2, i, j - 1] - ext
                if val >= best:
                    best = val
                    back = 2
                f[2, i, j] = best
                ptr[2, i, j] = back
            k = 0
            for t in range(1, 3):
                if f[t, i, j] > f[k, i, j]:
                    k = t
            state[i, j] = k
            v[i, j] = f[k, i, j]
    # Two future rows suffice for the reverse recurrence. Store only the through-match max-marginal.
    future = np.full((3, 3, m + 1), neg, np.float32)
    via = np.full((n, m), neg, np.float32)
    for i in range(n, -1, -1):
        h = i % 3
        future[h, :, :] = neg
        for j in range(m, -1, -1):
            if i == n and j == m:
                future[h, :, j] = 0
            else:
                mm = neg
                if i < n and j < m:
                    mm = z[i, j] + future[(i + 1) % 3, 0, j + 1]
                    if i + 1 < n:
                        mm = max(
                            mm,
                            0.75 * (z[i, j] + z[i + 1, j])
                            - stretch
                            + future[(i + 2) % 3, 0, j + 1],
                        )
                    if j + 1 < m:
                        mm = max(
                            mm,
                            0.75 * (z[i, j] + z[i, j + 1])
                            - stretch
                            + future[(i + 1) % 3, 0, j + 2],
                        )
                t = future[(i + 1) % 3, 1, j] if i < n else neg
                s = future[h, 2, j + 1] if j < m else neg
                future[h, 0, j] = max(mm, t - op, s - op)
                future[h, 1, j] = max(mm, t - ext, s - op)
                future[h, 2, j] = max(mm, t - op, s - ext)
            if i and j:
                via[i - 1, j - 1] = f[0, i, j] + future[h, 0, j]
    # -1 is NOT a stretched frame: it is an explicitly unpaired piece of audio.
    a = np.full(n, -1.0, np.float32)
    b = np.full(m, -1.0, np.float32)
    i = n
    j = m
    k = state[n, m]
    while i or j:
        back = ptr[k, i, j]
        if k == 1:
            i -= 1
            k = back
        elif k == 2:
            j -= 1
            k = back
        else:
            step = back // 3
            k = back % 3
            a[i - 1] = j - 1
            b[j - 1] = i - 1
            if step == 1:
                a[i - 2] = j - 1
                b[j - 1] = i - 1.5
                i -= 1
            if step == 2:
                b[j - 2] = i - 1
                a[i - 1] = j - 1.5
                j -= 1
            i -= 1
            j -= 1
    return a, b, via, v[n, m]


@dataclass
class Axis:
    t: np.ndarray
    source: np.ndarray
    status: np.ndarray  # 0=unmatched, 1=accepted, 2=ambiguous/low evidence
    evidence: np.ndarray
    run: np.ndarray
    decoder: str = "affine"
    path_run: np.ndarray | None = None

    def query(self, t):
        t = np.asarray(t, dtype=float)
        out = np.full(t.shape, np.nan)
        q = np.zeros(t.shape)
        step = np.median(np.diff(self.t)) if len(self.t) > 1 else 0.02
        for k in np.unique(self.run[self.run >= 0]):
            ix = np.flatnonzero(self.run == k)
            x = self.t[ix]
            sel = (t >= x[0] - step / 2) & (t < x[-1] + step / 2)
            out[sel] = np.interp(t[sel], x, self.source[ix])
            q[sel] = np.interp(t[sel], x, self.evidence[ix])
        return out, q


def _axis(mapping, other, t, u, via, best, z):
    n = len(t)
    src = np.full(n, np.nan)
    status = np.zeros(n, dtype=np.uint8)
    score = np.zeros(n)
    run = np.full(n, -1, dtype=np.int32)
    prev = -2
    last_j = -1
    gid = -1
    skip_cum = np.cumsum(other < 0)
    for i, p in enumerate(mapping):
        if p < 0:
            if best - float(via[i].max()) < MARGIN:
                status[i] = 2
            continue
        j = int(np.clip(np.rint(p), 0, len(u) - 1))
        center = np.interp(p, np.arange(len(u)), u)
        alternative = np.abs(u - center) > 0.14
        alt = float(via[i, alternative].max()) if np.any(alternative) else -1e20
        margin = max(0.0, float(best) - alt)
        em = float(z[i, j])
        src[i] = center
        # A plausible second location in the complete phrase is different from a high local cosine.
        score[i] = (1 - np.exp(-min(margin, 80.0) / 2)) / (
            1 + np.exp(-np.clip(em, -30, 30))
        )
        status[i] = 2
        if margin < MARGIN or em < -0.7:
            continue
        status[i] = 1
        if prev != i - 1 or skip_cum[j] != skip_cum[last_j]:
            gid += 1
        run[i] = gid
        prev = i
        last_j = j
    return Axis(t, src, status, score, run)


def decode(evidence, t, u, *, boundary_prior=None):
    z = np.ascontiguousarray(evidence, dtype="float32")
    t = np.asarray(t)
    u = np.asarray(u)
    if z.shape != (len(t), len(u)) or min(z.shape) < 1 or not np.isfinite(z).all():
        raise ValueError("Invalid acoustic evidence")
    path_evidence = z
    if boundary_prior is not None:
        prior = np.asarray(boundary_prior, dtype=np.float32)
        if (prior.shape != z.shape or not np.isfinite(prior).all()
                or np.any(prior < 0)):
            raise ValueError("Boundary prior must be finite, nonnegative, and match evidence")
        path_evidence = np.ascontiguousarray(z + prior)
    a, b, via, v = _lattice(path_evidence, OPEN, EXT, STRETCH)
    ax = _axis(a, b, t, u, via, v, z)
    bx = _axis(b, a, u, t, via.T, v, z.T)
    # If the opposite end of a match is ambiguous, do not leak it through the forward lookup.
    for x, y, raw in ((ax, bx, a), (bx, ax, b)):
        ix = np.flatnonzero(x.status == 1)
        bad = ix[y.status[np.rint(raw[ix]).astype(int)] != 1]
        x.status[bad] = 2
        x.run[bad] = -1
        start = np.r_[True, (np.diff(x.run) != 0)]
        x.run = np.where(x.run >= 0, np.cumsum(start), -1)
    return ax, bx


def pair_channels(fa, fb, v2sim=None):
    a, b = fa.x, fb.x
    z = cosine(a - 0.75 * a.mean(0), b - 0.75 * b.mean(0))
    n, m = z.shape
    i = np.arange(n)
    j = np.arange(m)
    context = 0.6 * z
    for d in (-2, 2):
        context += 0.2 * z[np.ix_((i + d).clip(0, n - 1), (j + d).clip(0, m - 1))]
    contrast = context - 0.5 * (
        context.max(1, keepdims=True) + context.max(0, keepdims=True)
    )
    v2 = np.zeros_like(z) if v2sim is None else np.clip(v2sim - np.median(v2sim), -1, 1)
    return np.stack((z, context, contrast, v2), axis=-1).astype("float32")


DEFAULT = np.array([2.0, 7.0, 1.5, 0.7, -3.9], dtype=np.float32)


def scores(channels, weights=DEFAULT):
    return channels @ weights[:4] + weights[4]
