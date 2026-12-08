"""Independent file, timestamp, pitch, and sampled audio-alignment checks for synthetic_v1."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from .dataset import records, dump, OUT
from .synthdata import (
    BASE,
    SR,
    hashfile,
    pitch_track,
    sample_pitch,
    sources,
    valid_wave,
    song_key,
)


def split_guard(base, rows):
    held = [p for p in records(OUT / "pairs.jsonl") if p["split"] != "train"]
    held_clips = {p[k]["id"]: p[k] for p in held for k in ("a", "b")}
    train_rows = [r for r in rows if r["method"] == "rhythm"]
    signatures = {
        r["source_id"]: json.loads((base / r["label"]).read_text(encoding="utf8"))
        for r in train_rows
    }
    collisions = {
        "clip_ids": len(set(signatures).intersection(held_clips)),
        "songs_after_normalization": len(
            {song_key(r["song"]) for r in train_rows}
            & {song_key(p["song"]) for p in held}
        ),
        "original_recording_md5": len(
            {d["source_md5"] for d in signatures.values()}
            & {r["source_md5"] for r in held_clips.values()}
        ),
        "identical_clip_file_sha256": len(
            {d["source_sha256"] for d in signatures.values()}
            & {hashfile(r["path"]) for r in held_clips.values()}
        ),
    }
    if any(collisions.values()):
        raise ValueError(f"Train/heldout overlap: {collisions}")
    return {"unique_heldout_clips_checked": len(held_clips), "overlaps": collisions}


def verify(base=BASE, cvec=True):
    base = Path(base)
    rows = list(records(base / "train.jsonl"))
    allowed, _ = sources()
    allow = {r["id"]: (s, r, t) for s, r, t in allowed}
    seen = set()
    a_cache = {}
    by = defaultdict(list)
    problems = []
    clipped = []
    ex = Counter()
    time_sample = set()
    measured = defaultdict(list)
    time_scores = defaultdict(list)
    for r in rows:
        # One reference per training song per method, selected without looking at sound quality.
        key = (r["song"], r["method"])
        if ex[key] == 0:
            time_sample.add(r["id"])
        ex[key] += 1
    if cvec:
        import torch
        from .features import Features
        from .alignment import align

        torch.set_num_threads(2)
        fs = Features(cache=False)
    for r in rows:
        assert r["split"] == "train" and r["id"] not in seen and r["source_id"] in allow
        seen.add(r["id"])
        song, ref, teacher = allow[r["source_id"]]
        assert song == r["song"]

        def p(k):
            return (base / r[k]).resolve()

        assert all(base.resolve() in p(k).parents for k in ("a", "b", "label"))
        data = json.loads(p("label").read_text(encoding="utf8"))
        assert all(data[k] == v for k, v in r.items())
        side = r["source_id"]
        if side not in a_cache:
            a, s = sf.read(p("a"), dtype="float32")
            assert s == SR and valid_wave(a)
            assert hashfile(p("a")) == data["source_sha256"] == hashfile(ref["path"])
            a_cache[side] = (len(a), pitch_track(a), set())
        n, track, kinds = a_cache[side]
        assert r["method"] not in kinds
        kinds.add(r["method"])
        assert hashfile(p("b")) == data["b_sha256"]
        b, s = sf.read(p("b"), dtype="float32")
        assert s == SR and valid_wave(b)
        m = len(b)
        x, y = np.array(data["knots_samples"]).T
        assert (
            len(x) > 2
            and x[0] == y[0] == 0
            and x[-1] == n
            and y[-1] == m
            and (np.diff(x) > 0).all()
            and (np.diff(y) > 0).all()
        )
        assert abs(r["duration_b_s"] - m / SR) < 1e-8
        g, z = np.array(data["mapping_10ms_s"]).T
        np.testing.assert_allclose(g, np.arange(0, n, 441) / SR, atol=1e-9, rtol=0)
        np.testing.assert_allclose(z, np.interp(g * SR, x, y) / SR, atol=6e-8, rtol=0)
        assert (np.diff(z) > 0).all()
        input_phones = [
            (ph, max(0, min(n, round(s * SR))), max(0, min(n, round(e * SR))))
            for ph, (s, e) in zip(
                teacher["phones"], teacher["phone_times"], strict=True
            )
        ]
        input_phones = [v for v in input_phones if v[1] < v[2]]
        phones = data["phones_s"]
        assert len(input_phones) == len(phones)
        pa = np.array([ph["a"] for ph in phones])
        pb = np.array([ph["b"] for ph in phones])
        assert [v[0] for v in input_phones] == [ph["phone"] for ph in phones]
        np.testing.assert_allclose(
            pa, np.asarray([v[1:] for v in input_phones]) / SR, rtol=0, atol=6e-8
        )
        np.testing.assert_allclose(pb, np.interp(pa * SR, x, y) / SR, rtol=0, atol=2e-7)
        assert np.all(pb[:, 1] > pb[:, 0])
        by[r["method"]].append(float(np.max(np.abs(b))))
        if np.mean(np.abs(b) > 0.99994) > 0.001:
            clipped.append(r["id"])
        tp, fb = pitch_track(b)
        fa = sample_pitch(np.interp(tp, y, x), *track)
        voiced = (fa > 0) & (fb > 0)
        n_v = int(voiced.sum())
        if n_v >= 30:
            shift = float(np.median(12 * np.log2(fb[voiced] / fa[voiced])))
            err = abs(shift - r["semitones"])
            measured[r["method"]].append(err)
            if err > 0.75:
                problems.append(
                    {
                        "id": r["id"],
                        "reason": "pitch median deviation >0.75 semitone",
                        "expected": r["semitones"],
                        "actual": shift,
                    }
                )
        else:
            problems.append(
                {"id": r["id"], "reason": "not enough jointly voiced frames"}
            )
        if cvec and r["id"] in time_sample:
            grid, path, _, _ = align(
                fs, {"path": str(p("a"))}, {"path": str(p("b"))}, "cvec"
            )
            ok = np.isfinite(path) & (grid > 0.1) & (grid < n / SR - 0.1)
            refpath = np.interp(grid[ok] * SR, x, y) / SR
            time_scores[r["method"]].append(
                float(np.median(abs(path[ok] - refpath)) * 1000) if ok.any() else None
            )
    assert (
        len(a_cache) == len(allow)
        and len(rows) == 2 * len(allow)
        and all(v[-1] == {"rhythm", "hifigan"} for v in a_cache.values())
    )
    summary = {
        "pairs_checked": len(rows),
        "source_copies_sha256_verified": len(a_cache),
        "split_audit": split_guard(base, rows),
        "phone_timestamps_and_10ms_maps": "passed for every pair",
        "pitch_check": "Praat on independently decoded B; median F0 change over jointly voiced frames, compared to requested semitones",
        "pitch_measured": {k: len(v) for k, v in measured.items()},
        "pitch_abs_error_semitones": {
            k: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
            for k, v in measured.items()
        },
        "pitch_warnings": problems,
        "clip_warnings": clipped,
        "cvec_diagnostic": {
            k: {
                "pairs": len(v),
                "median_of_pair_median_ms": float(
                    np.nanmedian(np.asarray(v, dtype=float))
                ),
            }
            for k, v in time_scores.items()
        },
    }
    dump(base / "qa.json", summary)
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("pitch_warnings", "clip_warnings")
            },
            ensure_ascii=False,
        ),
        "pitch_warnings",
        len(problems),
        "clip_warnings",
        len(clipped),
        flush=True,
    )
    return summary


if __name__ == "__main__":
    verify()
