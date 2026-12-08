"""Evaluate a held-out gap challenge in both paired-audio directions."""

import numpy as np
from .features import SR, Feat, extent, read


def feature(fs, w, kind):
    x, t = fs.extract(w, kind)
    return Feat(x.astype("float16").astype("float32"), t, len(w) / SR, extent(w))


def gap_challenge(fs, net, rows, predict):
    rows = list({r["song"]: r for r in rows}.values())
    recall = []
    retention = []
    matched_hit = []
    leak = []
    for r in rows:
        w = read(r["a"]["path"], r["a"].get("crop"))
        mid = len(w) / SR / 2
        anchors = [a for a, _ in r["anchors"] if 0.2 < a < len(w) / SR - 0.2]
        if not anchors:
            continue
        pos = int(round(min(anchors, key=lambda x: abs(x - mid)) * SR))
        n = round(0.24 * SR)
        pause = np.zeros(n, dtype="float32")
        fade = round(0.003 * SR)
        pause[:fade] = w[pos - 1] * np.linspace(1, 0, fade)
        pause[-fade:] = w[pos] * np.linspace(0, 1, fade)
        extended = np.r_[w[:pos], pause, w[pos:]]
        s = pos / SR
        e = (pos + n) / SR
        for teacher_extra in (False, True):
            a, b = (extended, w) if teacher_extra else (w, extended)
            fa = feature(fs, a, "cvec")
            fb = feature(fs, b, "mel")
            grid = (
                (np.arange(int(np.ceil(len(a) / SR * 44100 / 512))) + 0.5) * 512 / 44100
            )
            z = predict(net, fa, fb, grid)
            supported = np.isfinite(z)
            inside = (grid > s + 0.025) & (grid < e - 0.025)
            active = (grid > fa.active[0] + 0.04) & (grid < fa.active[1] - 0.04)
            match_mask = active & (
                (grid < s - 0.04) | (grid > (e if teacher_extra else s) + 0.04)
            )
            if teacher_extra:
                recall.append(float(np.mean(~supported[inside])))
                truth = grid - np.where(grid >= e, n / SR, 0.0)
            else:
                touches = (z > s + 0.015) & (z < e - 0.015)
                leak.append(float(np.mean(touches[active])) if active.any() else 1.0)
                truth = grid + np.where(grid >= s, n / SR, 0.0)
            if match_mask.any():
                retention.append(float(np.mean(supported[match_mask])))
                matched_hit.append(
                    float(np.mean(np.abs(z[match_mask] - truth[match_mask]) <= 0.050))
                )
    if not recall or not matched_hit:
        raise ValueError("No usable dev gap controls")
    return {
        "reference": "fixed 240 ms internal insert/delete at a labelled boundary; held-out vocal sources; excluding 25-40 ms around splice",
        "teacher_extra_pairs": len(recall),
        "student_extra_pairs": len(leak),
        "teacher_gap_mute_recall": float(np.mean(recall)),
        "student_gap_leak_fraction": float(np.mean(leak)),
        "matched_coverage": float(np.mean(retention)),
        "matched_hit50": float(np.mean(matched_hit)),
    }
