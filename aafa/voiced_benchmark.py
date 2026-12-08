"""Mistake benchmark. Edit labels/ASR reports NEVER enter the waveform-only alignment call."""

from collections import defaultdict
from tqdm import tqdm
import numpy as np
from .dataset import records, OUT, ROM
from .features import read, SR
from .voiced_edits import KINDS, choose_units, edit_wave, units_from_phones


def japanese(split, per_song):
    rows = [
        p
        for p in records(OUT / "pairs.jsonl")
        if p["split"] == split
        and p["kind"] == ("cross_phrase" if split == "cross" else "full")
    ]
    need = {p[k]["id"] for p in rows for k in ("a", "b")}
    phones = {}
    for fn in ("train.jsonl", "dev.jsonl"):
        for t in records(ROM / "pipeline_artifacts" / "dual_ctc" / fn):
            if t["id"] in need:
                phones[t["id"]] = (t["phones"], t["phone_times"])
    chosen = defaultdict(int)
    used = set()
    for p in rows:
        ids = [p[k]["source_md5"] for k in ("a", "b")]
        if chosen[p["song"]] >= per_song or used.intersection(ids):
            continue
        a, b = [read(p[k]["path"], p[k]["crop"]) for k in ("a", "b")]
        ph, x = phones[p["a"]["id"]]
        ph2, y = phones[p["b"]["id"]]
        if split == "cross":

            def cropped(names, times, span):
                pairs = [
                    (q, t)
                    for q, t in zip(names, times)
                    if t[0] >= span[0] - 0.0001 and t[1] <= span[1] + 0.0001
                ]
                return [v[0] for v in pairs], [v[1] for v in pairs]

            ph, x = cropped(ph, x, p["a"]["crop"])
            ph2, y = cropped(ph2, y, p["b"]["crop"])
        if ph != ph2:
            continue
        units = units_from_phones(
            [
                [
                    q,
                    *[round((u - p["a"]["crop"][0]) * SR) for u in v],
                    *[round((u - p["b"]["crop"][0]) * SR) for u in z],
                ]
                for q, v, z in zip(ph, x, y)
            ],
            SR,
        )
        rng = np.random.default_rng(int(p["id"][:8], 16))
        pick = choose_units(b, units, SR, rng)
        if pick is None:
            continue
        chosen[p["song"]] += 1
        used.update(ids)
        yield p["id"], p["song"], a, b, p["anchors"], pick


def eval_case(ax, bx, anchors, edit):
    base = np.asarray(anchors, dtype=float)
    points = base if edit is None else edit.warp_anchors(base)
    p, _ = ax.query(points[:, 0])
    err = np.abs(p - points[:, 1])
    out = {
        "anchors": len(p),
        "coverage": float(np.isfinite(p).mean()),
        "hit50": float((err <= 0.05).mean()),
    }
    if edit is None:
        return out
    u = edit.target
    s = edit.sr
    left, r = (edit.cut0 / s, edit.cut1 / s)
    out["target"] = u.name
    # Strict: the first original labelled boundary AFTER the edited location, within the next second.
    cut = r if edit.kind != "repeat" else u.b1 / s
    following = np.flatnonzero((base[:, 1] > cut + 0.015) & (base[:, 1] < cut + 1.0))
    if len(following):
        at, bt = base[following[0]]
        pred = ax.query([at])[0][0]
        out["next_hit50"] = float(
            np.isfinite(pred) and abs(pred - (bt + edit.put / s - (r - left))) <= 0.05
        )

    def rejected(side, x, y):
        core = (side.t > x + 0.035) & (side.t < y - 0.035)
        return float(np.mean(side.status[core] != 1)) if core.any() else None

    if edit.kind in ("missing", "replace"):
        v = rejected(ax, u.a0 / s, u.a1 / s)
        if v is not None:
            out["teacher_unavailable_rejected"] = v
    if edit.kind in ("extra", "replace"):
        v = rejected(bx, left, left + edit.put / s)
        if v is not None:
            out["extra_student_rejected"] = v
    if edit.kind == "repeat":
        v = [rejected(bx, u.b0 / s, u.b1 / s), rejected(bx, left, left + edit.put / s)]
        if None not in v:
            out["at_least_one_copy_rejected"] = max(v)
            out["at_least_one_copy_retained"] = 1 - min(v)
    tests = [
        v >= 0.8
        for k, v in out.items()
        if k
        in (
            "extra_student_rejected",
            "teacher_unavailable_rejected",
            "at_least_one_copy_rejected",
        )
    ]
    if edit.kind == "repeat" and "at_least_one_copy_retained" in out:
        # Rejecting BOTH copies is a safe abstention, NOT a correctly rendered repetition.
        tests.append(out["at_least_one_copy_retained"] >= 0.8)
    if tests and "next_hit50" in out:
        out["reject_and_rejoin"] = float(all(tests) and out["next_hit50"])
    return out


def benchmark(runtime, cases, *, progress=False, description="Validation"):
    detail = []
    if progress:
        cases = list(cases)
    with tqdm(
        total=len(cases) * len(KINDS) if progress else None,
        desc=description,
        unit="case",
        dynamic_ncols=True,
        ascii=True,
        disable=not progress,
        mininterval=0.6,
    ) as bar:
        for id_, song, a, b, anchors, pick in cases:
            ta = runtime.encode(a, False)
            for kind in KINDS:
                w, e = (b, None) if kind == "clean" else edit_wave(b, *pick, kind, SR)
                ax, bx = runtime.align(ta, runtime.encode(w, True))
                row = eval_case(ax, bx, anchors, e)
                detail.append({"id": id_, "song": song, "kind": kind, **row})
                bar.update()
    if not detail:
        raise ValueError("No eligible evaluation pairs")
    result = {}
    for kind in KINDS:
        rows = [r for r in detail if r["kind"] == kind]
        fields = {
            k
            for r in rows
            for k in r
            if k not in ("id", "song", "kind", "target", "anchors")
        }
        result[kind] = {
            "pairs": len(rows),
            **{k: float(np.mean([r[k] for r in rows if k in r])) for k in fields},
        }
    return {
        "averaging": "equal-weight cases; rejected includes uncertain/muted, hit50 counts abstentions as misses",
        "summary": result,
        "cases": detail,
    }
