"""Matched control pairs: shorten one existing internal rest and do absolutely nothing else."""

from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import numpy as np
import soundfile as sf
from .dataset import records, dump
from .vowel_pause import DEST, SR, compact, quiet_regions, dense
from .verify_vowel_pause import grid_reference

VER = "gap-only-1.0"
TARGET = 8000


def choose(w, phones, rng):
    options = []
    for i, (prev, nxt) in enumerate(zip(phones, phones[1:])):
        g0, g1 = prev[2], nxt[1]
        gap = g1 - g0
        if gap < int(0.115 * SR):
            continue
        for q0, q1 in quiet_regions(w, g0, g1):
            avail = min(
                q1 - q0 - int(0.006 * SR), gap - int(0.042 * SR), int(0.92 * SR)
            )
            if avail < max(int(0.042 * SR), int(gap * 0.15)):
                continue
            options.append((i, g0, g1, q0, q1, avail))
    if not options:
        return None
    weights = np.array([min((opt[-1] / SR) ** 0.6, 0.9) for opt in options])
    i, g0, g1, q0, q1, avail = options[
        rng.choice(len(options), p=weights / weights.sum())
    ]
    gap = g1 - g0
    low, high = [(0.16, 0.35), (0.36, 0.6), (0.61, 0.85)][int(rng.integers(3))]
    n = int(
        np.clip(
            round(rng.uniform(low, high) * gap),
            max(int(0.040 * SR), round(0.15 * gap)),
            avail,
        )
    )
    a0 = int(rng.integers(q0 + 90, q1 - 90 - n + 1))
    a1 = a0 + n

    def near_zero(pos):
        width = 44
        return (
            pos
            - width
            + int(np.argmin(np.abs(w[pos - width : pos + width + 1].astype("int32"))))
        )

    return i, near_zero(a0), near_zero(a1), g0, g1


def variant(arg):
    base, row = arg
    base = Path(base)
    sid = row["id"]
    lab = json.loads((base / row["label"]).read_text(encoding="utf8"))
    ph = [ph[:3] for ph in lab["phones_samples"]]
    if not any(r[1] - left[2] >= 0.115 * SR for left, r in zip(ph, ph[1:])):
        return None
    a, sr = sf.read(base / row["a"], dtype="int16")
    assert (
        sr == SR
        and hashlib.md5(a.astype("<i2", copy=False).tobytes()).hexdigest()
        == row["source_pcm_md5"]
    )
    rng = np.random.default_rng(int(sid[:16], 16) ^ 951201)
    selected = choose(a, ph, rng)
    if not selected:
        return None
    i, s, e, g0, g1 = selected
    d = e - s
    b = np.concatenate((a[:s], a[e:]))
    assert (
        0 < d < g1 - g0
        and g0 <= s < e <= g1
        and np.sqrt(np.mean(a[s:e].astype(float) ** 2)) < 130
    )
    folder = base / "gap_only" / sid[:2]
    folder.mkdir(exist_ok=True, parents=True)
    wave = folder / (sid + "-B.flac")
    label = folder / (sid + ".json")
    tmp = wave.with_suffix(".part")
    sf.write(tmp, b, SR, format="FLAC", subtype="PCM_16", compression_level=0.25)
    tmp.replace(wave)
    disk, sr = sf.read(wave, dtype="int16")
    assert (
        sr == SR
        and len(disk) == len(a) - d
        and np.array_equal(disk[:s], a[:s])
        and np.array_equal(disk[s:], a[e:])
    )
    del b
    segments = [
        ["copy", 0, s, 0, s, -1],
        ["pause_delete", s, e, s, s, i],
        ["copy", e, len(a), s, len(disk), -1],
    ]
    pb = []
    for q, left, r in ph:
        assert r <= s or left >= e
        offset = d if left >= e else 0
        u, v = left - offset, r - offset
        assert np.array_equal(a[left:r], disk[u:v])
        pb.append([q, left, r, u, v])
    gap_a = g1 - g0
    gap_b = pb[i + 1][3] - pb[i][4]
    assert gap_a - gap_b == d
    z = {
        **lab,
        "id": sid + "-gap",
        "version": VER,
        "b_frames": len(disk),
        "segments_samples": segments,
        "phones_samples": pb,
        "b_at_a_10ms_samples": dense(
            np.arange(0, len(a), 441, dtype="int64"), segments
        ),
        "a_at_b_10ms_samples": dense(
            np.arange(0, len(disk), 441, dtype="int64"), segments, True
        ),
        "gap_samples": {"a": [g0, g1], "b": [g0, g1 - d]},
    }
    compact(label, z)
    readback = json.loads(label.read_text(encoding="utf8"))
    for rev, n, key in [
        (0, len(a), "b_at_a_10ms_samples"),
        (1, len(disk), "a_at_b_10ms_samples"),
    ]:
        assert np.array_equal(
            [-1 if x is None else x for x in readback[key]],
            grid_reference(segments, n, rev),
        )
    return {
        **row,
        "id": z["id"],
        "base_pair": sid,
        "variant": "gap_only",
        "b": wave.relative_to(base).as_posix(),
        "label": label.relative_to(base).as_posix(),
        "b_frames": len(disk),
        "vowels_lengthened": 0,
        "vowels_shortened": 0,
        "deleted_frames": d,
        "inserted_frames": 0,
        "pause_kind": "pause_delete",
        "original_gap_frames": gap_a,
        "remaining_gap_frames": gap_b,
        "all_phones_pcm_verified": len(ph),
    }


def write_rows(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def build(base=DEST, workers=8, target=TARGET):
    base = Path(base)
    main = list(records(base / "train.jsonl"))
    out = []
    i = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while i < len(main) and len(out) < target:
            batch = main[i : i + min(768, target - len(out))]
            i += len(batch)
            out.extend(
                x
                for x in pool.map(
                    variant, [(str(base), r) for r in batch], chunksize=12
                )
                if x is not None
            )
            if i % 3072 == 0:
                print("gap-only checked", i, "saved", len(out), flush=True)
    assert out and len({r["id"] for r in main + out}) == len(main) + len(out)
    write_rows(base / "gap_only.jsonl", out)
    write_rows(
        base / "train_all.jsonl",
        sorted(main + out, key=lambda r: hashlib.sha256(r["id"].encode()).digest()),
    )
    q = np.array([r["deleted_frames"] / SR for r in out])
    ratios = np.array(
        [r["remaining_gap_frames"] / r["original_gap_frames"] for r in out]
    )
    c = Counter(r["pause_kind"] for r in main + out)
    bframes = sum(r["b_frames"] for r in main + out)
    added = sum(r["inserted_frames"] for r in main + out)
    info = {
        "variant": "only one existing internal rest shortened; no phoneme or other audio changed",
        "distinct_sources_base": len(main),
        "extra_gap_only_pairs": len(out),
        "combined_pairs": len(main) + len(out),
        "base_B_hours": sum(r["b_frames"] for r in main) / SR / 3600,
        "extra_B_hours": sum(r["b_frames"] for r in out) / SR / 3600,
        "combined_B_hours": bframes / SR / 3600,
        "combined_B_hours_without_inserted_silence": (bframes - added) / SR / 3600,
        "combined_pause_counts": dict(c),
        "extra_gap_reduction_ms_p05_p50_p95": (np.percentile(q, [5, 50, 95]) * 1000)
        .round(1)
        .tolist(),
        "extra_gap_shortened_by_at_least_half": int(np.sum(ratios <= 0.5)),
        "extra_all_phones_pcm_verified": sum(r["all_phones_pcm_verified"] for r in out),
    }
    dump(base / "gap_only_summary.json", info)
    ex = min(
        out,
        key=lambda r: abs(r["original_gap_frames"] / SR - 0.60)
        + 2 * abs(r["remaining_gap_frames"] / SR - 0.18)
        + 0.05 * abs(r["a_frames"] / SR - 4.8),
    )
    a, _ = sf.read(base / ex["a"], dtype="int16")
    b, _ = sf.read(base / ex["b"], dtype="int16")
    outdir = base / "listen"
    outdir.mkdir(exist_ok=True)
    sf.write(
        outdir / "gap_only_shorter.wav",
        np.concatenate((a, np.zeros(round(0.55 * SR), np.int16), b)),
        SR,
        subtype="PCM_16",
    )
    dump(
        outdir / "gap_only_shorter.json",
        {
            "id": ex["id"],
            "order": "A then B; 0.55 s between playbacks",
            "gap_a_ms": ex["original_gap_frames"] * 1000 / SR,
            "gap_b_ms": ex["remaining_gap_frames"] * 1000 / SR,
            "advance_ms": ex["deleted_frames"] * 1000 / SR,
            "label": ex["label"],
        },
    )
    print(info, flush=True)


if __name__ == "__main__":
    build()
