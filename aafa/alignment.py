"""Shared audio-only alignment and fixed 10 ms output grid."""

import numpy as np
import torch
from numba import njit


@njit(cache=True)
def _path(cost):
    n, m = cost.shape
    back = np.zeros((n, m), np.uint8)
    last = np.full(m + 1, np.inf)
    last[0] = 0.0
    cur = np.empty(m + 1)
    penalty = 0.08
    for i in range(n):
        cur[0] = np.inf
        for j in range(m):
            d = last[j]
            u = last[j + 1] + penalty
            left_cost = cur[j] + penalty
            if d <= u and d <= left_cost:
                best = d
                k = 0
            elif u <= left_cost:
                best = u
                k = 1
            else:
                best = left_cost
                k = 2
            cur[j + 1] = best + cost[i, j]
            back[i, j] = k
        last, cur = cur, last
    i = n - 1
    j = m - 1
    lo = np.full(n, m)
    hi = np.full(n, -1)
    while True:
        lo[i] = min(lo[i], j)
        hi[i] = max(hi[i], j)
        if i == 0 and j == 0:
            break
        k = back[i, j]
        i -= int(k != 2)
        j -= int(k != 1)
    return (lo + hi) * 0.5


def cosine(a, b, center=False):
    if center:
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
    return (a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)) @ (
        b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    ).T


def decode(sim, a, b):
    grid = np.arange(int(np.ceil(a.duration * 100 - 1e-8))) / 100
    z = np.full(len(grid), np.nan)
    ia = np.flatnonzero((a.t >= a.active[0]) & (a.t < a.active[1]))
    ib = np.flatnonzero((b.t >= b.active[0]) & (b.t < b.active[1]))
    if len(ia) and len(ib):
        idx = _path(
            np.ascontiguousarray(
                1 - np.clip(sim[np.ix_(ia, ib)], -1, 1), dtype=np.float32
            )
        )
        bt = np.interp(idx, np.arange(len(ib)), b.t[ib])
        valid = (grid >= a.active[0]) & (grid < a.active[1])
        z[valid] = np.interp(grid[valid], a.t[ia], bt)
    return grid, z


def align(features, a, b, method="cvec", variant="orig", model=None):
    fa = features.get(a, "mel" if method == "mel" else "cvec")
    fb = features.get(b, "cvec" if method == "cvec" else "mel", variant)
    if method == "tifa":
        if model is None:
            raise ValueError("TIFA adapter required")
        with torch.no_grad():
            sim = model(fa, fb).float().cpu().numpy()
    else:
        sim = cosine(fa.x, fb.x, method == "mel")
    grid, z = decode(sim, fa, fb)
    return grid, z, fa, fb


def export(a, b, method, grid, z):
    return {
        "a": str(a),
        "b": str(b),
        "direction": "A_to_B",
        "method": method,
        "unit": "second",
        "step_s": 0.01,
        "mapping": [
            [round(float(x), 3), round(float(y), 6) if np.isfinite(y) else None]
            for x, y in zip(grid, z)
        ],
    }
