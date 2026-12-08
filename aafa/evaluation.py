"""Pairwise and song-macro metrics; teacher agreement and warp truth never mixed."""

from collections import defaultdict
import numpy as np
from .dataset import OUT, records, dump
from .alignment import align, export


def errors(g, z, anchors):
    a, b = np.array(anchors).T
    finite = np.isfinite(z)
    if not finite.any():
        return np.full(len(a), np.nan)
    pred = np.interp(a, g[finite], z[finite], left=np.nan, right=np.nan)
    return 1000 * np.abs(pred - b)


def stats(e):
    good = np.isfinite(e)
    x = e[good]
    return {
        "n": len(e),
        "mapped": int(good.sum()),
        "coverage": float(good.mean()),
        "mae_ms": float(x.mean()) if len(x) else None,
        "p90_ms": float(np.quantile(x, 0.9)) if len(x) else None,
        "hit50": float(np.sum(x <= 50.000001) / len(e)),
    }


def summary(rows):
    by = defaultdict(list)
    for r, e in rows:
        by[r["song"]].append(e)
    per = {s: stats(np.concatenate(es)) for s, es in by.items()}
    pooled = stats(np.concatenate([e for _, e in rows]))
    macro = {
        k: float(np.mean([v[k] for v in per.values()]))
        if all(v[k] is not None for v in per.values())
        else None
        for k in ("mae_ms", "p90_ms", "hit50", "coverage")
    }
    return {
        "pairs": len(rows),
        "songs": len(per),
        "pooled": pooled,
        "song_macro": macro,
        "by_song": per,
    }


def evaluate(fs, split, method, model=None, limit=None):
    rows = [p for p in records(OUT / "pairs.jsonl") if p["split"] == split][:limit]
    allres = defaultdict(list)
    variants = []
    seen = set()
    clips = []
    for p in rows:
        key = (p["song"], p["a"]["id"], tuple(p["a"]["crop"]))
        if key not in seen:
            clips.append(p)
            seen.add(key)
    # Fixed subset for independent time-warp diagnostics, same for each method.
    warp = {}
    per = defaultdict(int)
    for p in clips:
        if per[p["song"]] < 3:
            warp[p["id"]] = int(p["id"][:6], 16)
            per[p["song"]] += 1
    for i, p in enumerate(rows):
        for v in ("orig", "p5"):
            g, z, fa, fb = align(fs, p["a"], p["b"], method, v, model)
            e = errors(g, z, p["anchors"])
            allres[v].append((p, e))
            variants.append(
                dict(
                    pair=p["id"],
                    song=p["song"],
                    condition=v,
                    a_style=p["a"]["style"],
                    b_style=p["b"]["style"],
                    **stats(e),
                )
            )
            if not limit and i == 0 and v == "orig" and split == "valid":
                dump(
                    OUT / f"example-{method}.json",
                    export(p["a"]["path"], p["b"]["path"], method, g, z),
                )
        if p["id"] in warp:
            v = "warp:" + str(warp[p["id"]])
            g, z, fa, fb = align(fs, p["a"], p["a"], method, v, model)
            x = np.arange(max(0.05, fa.active[0] + 0.05), fa.active[1] - 0.05, 0.05)
            if len(x):
                y = np.interp(x, *fb.knots.T)
                allres["known_warp"].append((p, errors(g, z, np.column_stack([x, y]))))
        if (i + 1) % 25 == 0:
            print(split, method, i + 1, "/", len(rows), flush=True)
    dest = OUT / ("smoke" if limit else "reports")
    result = {
        "split": split,
        "method": method,
        "reference": {
            "orig": "TIFA teacher",
            "p5": "same TIFA teacher timestamps",
            "known_warp": "programmed piecewise warp (no teacher)",
        },
        "metrics": {v: summary(es) for v, es in allres.items()},
        "per_pair": variants,
    }
    dump(dest / f"{split}-{method}.json", result)
    print(
        split,
        method,
        {v: round(r["song_macro"]["mae_ms"], 1) for v, r in result["metrics"].items()},
        flush=True,
    )
    return result
