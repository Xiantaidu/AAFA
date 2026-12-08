"""Read back the released corpus against the TIFA teacher and explicit edit script."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
import soundfile as sf
from .dataset import records, dump
from .vowel_pause import DEST, SR, MAN, VOWELS, GUARD, heldout, origin, canon


def grid_reference(segments, n, reverse):
    # Independent half-open interval implementation (no use of generator mapper).
    # A few seconds at 44.1 kHz already overflow int32 when scaling by interval length.
    g = np.arange(0, n, 441, dtype=np.int64)
    out = np.full(len(g), -2, dtype="int64")
    for k, a, z, b, y, idx in segments:
        if reverse:
            a, z, b, y = b, y, a, z
        if z == a:
            continue
        i, j = (a + 440) // 441, (z + 440) // 441
        if y == b:
            out[i:j] = -1
        else:
            out[i:j] = np.rint((g[i:j] - a) * (y - b) / (z - a)).astype("int64") + b
    if np.any(out == -2):
        raise ValueError("Uncovered time")
    return out


def verify_row(arg):
    root, row, ph, mora_ends = arg
    root = Path(root)
    pa = root / row["a"]
    p_b = root / row["b"]
    lab = json.loads((root / row["label"]).read_text(encoding="utf8"))
    a, sr = sf.read(pa, dtype="int16")
    b, br = sf.read(p_b, dtype="int16")
    assert (
        sr == br == SR
        and len(a) == row["a_frames"] == lab["a_frames"]
        and len(b) == row["b_frames"] == lab["b_frames"]
    )
    assert (
        row["id"] == lab["id"]
        and hashlib.md5(a.astype("<i2", copy=False).tobytes()).hexdigest()
        == row["source_pcm_md5"]
        == lab["source_pcm_md5"]
    )
    counts = Counter()
    segments = lab["segments_samples"]
    aa = bb = 0
    for k, left, h, u, v, idx in segments:
        assert (left, u) == (aa, bb) and h >= left and v >= u and (h > left or v > u)
        if k == "copy":
            assert np.array_equal(a[left:h], b[u:v])
            counts["copied_frames"] += h - left
        elif k == "vowel":
            q, s, e = ph[idx]
            assert (
                q in VOWELS
                and s + GUARD <= left < h <= e - GUARD
                and v > u
                and h - left != v - u
            )
            counts["edited_vowels"] += 1
        elif k == "pause_delete":
            assert (
                v == u
                and all(e <= left or s >= h for _, s, e in ph)
                and np.sqrt(np.mean(a[left:h].astype(float) ** 2)) < 130
            )
            counts["removed"] += h - left
        else:
            assert (
                k in ("pause_new", "pause_extend", "pause_edge")
                and h == left
                and all(not s < left < e for _, s, e in ph)
            )
            margin = round(0.003 * SR)
            assert v - u > 2 * margin and not b[u + margin : v - margin].any()
            counts["added"] += v - u
            if k == "pause_new":
                assert (
                    ph[idx][0] in VOWELS
                    and ph[idx][2] == left
                    and min(abs(m - left) for m in mora_ends) <= 0.004 * SR
                )
            if k == "pause_edge":
                assert left in (0, len(a))
        aa, bb = h, v
    assert (
        (aa, bb) == (len(a), len(b))
        and counts["added"] == row["inserted_frames"]
        and counts["removed"] == row["deleted_frames"]
    )
    assert counts["edited_vowels"] > 0
    assert len(ph) == len(lab["phones_samples"])
    for source, (q, s, e, left, h) in zip(ph, lab["phones_samples"]):
        assert tuple(source) == (q, s, e) and 0 <= left < h <= len(b)
        if q not in VOWELS:
            assert np.array_equal(a[s:e], b[left:h])
            counts["consonants"] += 1
            counts["consonant_frames"] += e - s
    for rev, n, key in [
        (False, len(a), "b_at_a_10ms_samples"),
        (True, len(b), "a_at_b_10ms_samples"),
    ]:
        ref = grid_reference(segments, n, rev)
        stored = np.asarray([-1 if p is None else p for p in lab[key]])
        assert np.array_equal(stored, ref)
        counts["null_B_grid" if rev else "null_A_grid"] += int((ref == -1).sum())
    counts["pairs"] = 1
    counts["a_frames"] = len(a)
    counts["b_frames"] = len(b)
    return counts


def audit(root=DEST, workers=8):
    root = Path(root)
    rows = list(records(root / "train.jsonl"))
    byid = {r["source_id"]: r for r in rows}
    assert len(byid) == len(rows) == len({r["source_pcm_md5"] for r in rows})
    groups, songs, keys, md, pcm, heldids = heldout()
    jobs = []
    for teacher in records(MAN / "train.jsonl"):
        r = byid.get(teacher["id"])
        if r is None:
            continue
        cat, orig_hash, title, full = origin(teacher["song"])
        assert (
            cat == r["corpus"]
            and orig_hash == r["source_md5"]
            and title == r["song_key"]
            and teacher["song"] not in groups
            and title not in (songs | keys)
            and (cat != "web_dry" or not any(s in canon(full) for s in songs))
            and orig_hash not in md
            and r["source_pcm_md5"] not in pcm
            and r["source_id"] not in heldids
        )
        n = r["a_frames"]
        ph = [
            (q, min(n, max(0, round(left * SR))), min(n, max(0, round(h * SR))))
            for q, (left, h) in zip(
                teacher["phones"], teacher["phone_times"], strict=True
            )
        ]
        jobs.append(
            (str(root), r, ph, [round(end * SR) for _, end in teacher["mora_times"]])
        )
    assert len(jobs) == len(rows)
    counts = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, c in enumerate(pool.map(verify_row, jobs, chunksize=16), 1):
            counts.update(c)
            if i % 8000 == 0:
                print("verified pairs", i, flush=True)
    result = {
        "source": "decoded A/B FLAC + teacher train manifest, not regenerated audio",
        "counts": dict(counts),
        "B_hours": counts["b_frames"] / SR / 3600,
        "B_hours_without_inserted_silence": (counts["b_frames"] - counts["added"])
        / SR
        / 3600,
        "unique_A_hours": counts["a_frames"] / SR / 3600,
        "consonant_hours_exact_pcm": counts["consonant_frames"] / SR / 3600,
        "heldout_or_duplicate_records": 0,
    }
    assert result["B_hours_without_inserted_silence"] > 50
    dump(root / "qa.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    audit()
