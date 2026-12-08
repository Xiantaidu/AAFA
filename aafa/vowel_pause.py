"""Train-only Japanese dry vocal pairs. Exactly copied consonants, separately labelled rests."""

from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from .dataset import ROM, ROOT, OUT, records, dump
from .synthdata import SR, song_key, wsola

DEST = ROOT / "dataset" / "vowel_pause_v2"
VERSION = "vowel-pause-2.0"
VOWELS = frozenset(("a", "i", "u", "e", "o"))
GUARD = round(0.018 * SR)
STEMS = ROM / "dataset" / "sliced" / "jsons"
MAN = ROM / "pipeline_artifacts" / "dual_ctc"


def compact(p, d):
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(
        json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf8",
    )
    tmp.replace(p)


def flacmeta(path):
    with open(path, "rb") as f:
        h = f.read(42)
    if (
        len(h) != 42
        or h[:4] != b"fLaC"
        or (h[4] & 127) != 0
        or int.from_bytes(h[5:8], "big") != 34
    ):
        return None
    u = int.from_bytes(h[18:26], "big")
    key = h[26:42].hex()
    if (u >> 44, 1 + ((u >> 41) & 7), 1 + ((u >> 36) & 31)) != (
        SR,
        1,
        16,
    ) or key == "0" * 32:
        return None
    return u & ((1 << 36) - 1), key


def canon(s):
    return song_key(s).translate(
        str.maketrans({"时": "時", "呗": "唄", "鸟": "鳥", "蓝": "藍"})
    )


@lru_cache(None)
def origin(group):
    p = STEMS / (group + ".json")
    if not p.is_file():
        return "", "", "", ""
    meta = json.loads(p.read_text(encoding="utf-8-sig")).get("source", {})
    s = Path(meta.get("path", ""))
    md = meta.get("md5", "").lower()
    low = [x.lower() for x in s.parts]
    stem = re.sub(r"(?i)[ _.-]*(?:dry|vocals?)(?:[ _.-]*only)?$", "", s.stem)
    if "paired_speech_group" in low:
        return "", md, "", s.stem
    if "web_song" in low:
        if not any(z in s.stem.lower() for z in ("dry", "vocal")):
            return "", md, "", s.stem
        return "web_dry", md, canon(re.split(r"\s+[-–—]\s+", stem, maxsplit=1)[0]), stem
    if "japanese" in low and any(x.startswith("ja-") for x in low):
        return "JA_singing", md, canon(s.parts[-3]), s.parts[-3]
    if "my_idol_songs" in low:
        return "idol", md, "idol:" + canon(s.parent.name), s.parent.name
    for family in (
        "kiritan_singing",
        "itako_singing",
        "pjs_corpus_ver1.1",
        "jsut-song_ver1",
        "acv-001_full_length_ja",
    ):
        if family in low:
            return family, md, family + ":" + canon(stem), stem
    return "", md, "", stem


def heldout():
    groups = set()
    songs = set()
    keys = set()
    md = set()
    pcm = set()
    ids = set()

    def addfile(path):
        a = flacmeta(path)
        if a:
            pcm.add(a[1])

    for p in records(OUT / "pairs.jsonl"):
        if p["split"] == "train":
            continue
        songs.add(canon(p["song"]))
        for k in ("a", "b"):
            r = p[k]
            md.add(r["source_md5"])
            ids.add(r["id"])
            addfile(r["path"])
    for r in records(MAN / "dev.jsonl"):
        groups.add(r["song"])
        _, m, key, _ = origin(r["song"])
        ids.add(r["id"])
        addfile(r["audio"])
        if m:
            md.add(m)
        if key:
            keys.add(key)
    return groups, songs, keys, md, pcm, ids


def candidates():
    groups, songs, keys, md, held_pcm, ids = heldout()
    seen = set(held_pcm)
    rejected = Counter()
    result = []
    for r in records(MAN / "train.jsonl"):
        cat, h, key, stem = origin(r["song"])
        phones = r["phones"]
        tt = r["phone_times"]
        p = Path(r["audio"])
        if not cat or len(h) != 32:
            rejected["not_verified_singing_source"] += 1
            continue
        if (
            r["id"] in ids
            or r["song"] in groups
            or h in md
            or key in keys
            or key in songs
            or (cat == "web_dry" and any(s in canon(stem) for s in songs))
        ):
            rejected["heldout_recording_or_title"] += 1
            continue
        if not (
            (ROM / "dataset" / "tifa_output") in Path(r["textgrid"]).parents
            and 0.8 <= r["duration"] <= 25
            and len(tt) == len(phones)
            and tt
        ):
            rejected["metadata"] += 1
            continue
        if not p.is_file():
            rejected["missing"] += 1
            continue
        fm = flacmeta(p)
        if not fm or fm[1] in seen:
            rejected["invalid_or_duplicate_pcm"] += 1
            continue
        n, pcm = fm
        ph = [
            [q, max(0, min(n, round(s * SR))), max(0, min(n, round(e * SR)))]
            for q, (s, e) in zip(phones, tt)
        ]
        if any(e <= s for _, s, e in ph) or any(
            v[1] < u[2] for u, v in zip(ph, ph[1:])
        ):
            rejected["invalid_phone_boundaries"] += 1
            continue
        if not any(q in VOWELS and e - s >= 0.120 * SR for q, s, e in ph):
            rejected["no_safe_vowel"] += 1
            continue
        seen.add(pcm)
        sid = hashlib.sha256((VERSION + "|" + r["id"]).encode()).hexdigest()[:20]
        result.append(
            {
                "id": sid,
                "source_id": r["id"],
                "path": str(p),
                "group": r["song"],
                "song_key": key,
                "corpus": cat,
                "source_md5": h,
                "pcm": pcm,
                "n": n,
                "ph": ph,
                "moras": [
                    (round(s * SR), round(e * SR)) for s, e in r.get("mora_times", [])
                ],
            }
        )
    result.sort(key=lambda r: r["id"])
    return result, rejected


def vowel_ops(ph, rng):
    eligible = [
        (i, s, e)
        for i, (q, s, e) in enumerate(ph)
        if q in VOWELS and e - s >= 0.120 * SR
    ]
    take = min(
        len(eligible), max(1, int(np.ceil(len(eligible) * rng.uniform(0.30, 0.68))))
    )
    picked = rng.choice(len(eligible), take, replace=False)
    ops = []
    phrase = float(rng.uniform(-0.14, 0.16))
    for ix in picked:
        i, s, e = eligible[int(ix)]
        a = s + GUARD
        b = e - GUARD
        k = rng.uniform(0.65, 0.91) if rng.random() < 0.5 else rng.uniform(1.13, 1.56)
        k = float(np.clip(k + phrase, 0.62, 1.67))
        k = 0.91 if 0.91 < k < 1 else 1.10 if 1 <= k < 1.10 else k
        ops.append(("vowel", a, b, round((b - a) * k), i))
    return ops


def quiet_regions(w, lo, hi):
    # Delete only a quiet run interior to an unlabelled gap, never an entire breath.
    win = 220
    margin = round(0.018 * SR)
    lo += margin
    hi -= margin
    n = (hi - lo) // win
    if n < 10:
        return []
    v = w[lo : lo + n * win].reshape(n, win).astype("float32")
    ok = ((v * v).mean(axis=1) < 100**2) & (np.max(abs(v), axis=1) < 550)
    ix = np.flatnonzero(np.diff(np.r_[False, ok, False].astype("int8")))
    return [(lo + a * win, lo + b * win) for a, b in ix.reshape(-1, 2) if b - a >= 10]


def pause_op(w, ph, moras, rng):
    n = len(w)
    p = rng.random()
    if p < 0.40:
        return None
    gaps = [
        (i, left[2], r[1])
        for i, (left, r) in enumerate(zip(ph, ph[1:]))
        if r[1] - left[2] >= int(0.075 * SR)
    ]
    if p < 0.75 and gaps:
        rng.shuffle(gaps)
        for i, lo, hi in gaps[:7]:
            runs = quiet_regions(w, lo, hi)
            if not runs:
                continue
            left, r = max(runs, key=lambda z: z[1] - z[0])
            mid = (left + r) // 2
            if p < 0.57:
                d = min(
                    int(rng.uniform(0.035, 0.24) * SR),
                    round((r - left) * rng.uniform(0.35, 0.7)),
                )
                a = mid - d // 2
                b = a + d
                if b - a >= 0.025 * SR:
                    # Pick low-amplitude cut sites; no neighbouring samples are faded or discarded.
                    j = 45
                    a += (
                        int(np.argmin(np.abs(w[a - j : a + j + 1].astype("int32")))) - j
                    )
                    b += (
                        int(np.argmin(np.abs(w[b - j : b + j + 1].astype("int32")))) - j
                    )
                    return ("pause_delete", a, b, 0, i)
            else:
                return (
                    "pause_extend",
                    mid,
                    mid,
                    int(rng.triangular(0.065, 0.15, 0.42) * SR),
                    i,
                )
    if p >= 0.94:
        pos = 0 if rng.random() < 0.5 else n
        return ("pause_edge", pos, pos, int(rng.triangular(0.055, 0.15, 0.4) * SR), -1)
    # At a mora boundary after a sustained vowel, before the next syllable's onset.
    # No cuts through a consonant, glide, geminate or busy run of short syllables.
    if len(moras) < 4:
        return None
    ends = {b for a, b in moras[1:-1]}
    locations = []
    for i, ((q, s, e), (q2, s2, e2)) in enumerate(zip(ph, ph[1:])):
        if (
            q not in VOWELS
            or q2 in VOWELS
            or q2 in ("cl", "N", "y", "w")
            or e - s < 0.135 * SR
            or s2 - e > 0.045 * SR
        ):
            continue
        if min(e, n - e) < 0.39 * SR or not any(abs(e - m) <= 0.004 * SR for m in ends):
            continue
        # Prefer a longer preceding syllable and a quiet boundary; keep some random variety.
        level = float(
            np.mean(np.abs(w[max(0, e - 132) : min(n, e + 132)].astype("int32")))
        )
        locations.append((i, e, (e - s) ** 0.75 / (180 + level) ** 0.45))
    if not locations:
        return None
    weights = np.array([v[2] for v in locations])
    i, e, _ = locations[rng.choice(len(locations), p=weights / weights.sum())]
    return ("pause_new", e, e, int(rng.triangular(0.070, 0.16, 0.37) * SR), i)


def warp_vowel(part, n):
    w = part.astype("float32") / 32768
    z = wsola(w, np.array([0, len(part)]), np.array([0, n]))
    f = min(round(0.009 * SR), len(part) // 4, n // 4)
    blend = np.linspace(0, 1, f, dtype="float32")
    z[:f] = w[:f] * (1 - blend) + z[:f] * blend
    z[-f:] = z[-f:] * (1 - blend) + w[-f:] * blend
    return np.clip(np.rint(z * 32768), -32768, 32767).astype("int16")


def inserted_silence(w, a, n):
    # Anti-click ramps live inside the new pause, never on source samples.
    v = np.zeros(n, dtype="int16")
    f = min(round(0.003 * SR), n // 4)
    r = np.linspace(1, 0, f)
    if a:
        v[:f] = np.rint(w[a - 1] * r).astype("int16")
    if a < len(w):
        v[-f:] = np.rint(w[a] * r[::-1]).astype("int16")
    return v


def render(w, ph, moras, rng):
    ops = vowel_ops(ph, rng)
    pause = pause_op(w, ph, moras, rng)
    if pause:
        ops.append(pause)
    chunks = []
    segments = []
    a = b = 0

    def emit(k, left, r, z, i):
        nonlocal b
        chunks.append(z)
        segments.append([k, int(left), int(r), int(b), int(b + len(z)), int(i)])
        b += len(z)

    for kind, left, r, d, i in sorted(ops, key=lambda op: op[1]):
        if left < a:
            raise ValueError("overlapping edits")
        if a < left:
            emit("copy", a, left, w[a:left], -1)
        if kind == "vowel":
            v = warp_vowel(w[left:r], d)
        elif kind == "pause_delete":
            v = w[:0]
        else:
            v = inserted_silence(w, left, d)
        emit(kind, left, r, v, i)
        a = r
    if a < len(w):
        emit("copy", a, len(w), w[a:], -1)
    return np.concatenate(chunks), segments


def mapped_points(t, segs, reverse=False, ends=False):
    a, b = (3, 1) if reverse else (1, 3)
    valid = [s for s in segs if s[a + 1] > s[a]]
    arr = np.array([[s[a], s[a + 1], s[b], s[b + 1]] for s in valid], dtype=np.int64)
    t = np.asarray(t, dtype=np.int64)
    idx = np.searchsorted(arr[:, 1], t, side="left" if ends else "right").clip(
        0, len(arr) - 1
    )
    x0, x1, y0, y1 = arr[idx].T
    vals = y0 + np.rint((t - x0) * (y1 - y0) / (x1 - x0)).astype(np.int64)
    return np.where(y0 == y1, -1, vals)


def dense(t, segs, rev=False):
    return [None if z < 0 else int(z) for z in mapped_points(t, segs, rev)]


def prove(a, b, ph, segments, pb):
    ca = cb = 0
    nc = 0
    unmatched = 0
    for k, s, e, u, v, i in segments:
        if (s, u) != (ca, cb):
            raise ValueError("broken segment graph")
        if k == "copy":
            if not np.array_equal(a[s:e], b[u:v]):
                raise ValueError("copied region modified")
        elif k == "vowel":
            if not (
                ph[i][0] in VOWELS
                and ph[i][1] + GUARD <= s < e <= ph[i][2] - GUARD
                and v > u
            ):
                raise ValueError("non-vowel stretch")
        elif k == "pause_delete":
            if not (u == v and s < e and all(y <= s or x >= e for q, x, y in ph)):
                raise ValueError("removed labelled sound")
        elif k.startswith("pause_"):
            if not (s == e and v > u and all(not x < s < y for q, x, y in ph)):
                raise ValueError("inserted inside phone")
            unmatched += v - u
        else:
            raise ValueError(k)
        ca, cb = e, v
    if (ca, cb) != (len(a), len(b)):
        raise ValueError("invalid endpoints")
    for (q, s, e), (left, r) in zip(ph, pb, strict=True):
        if not (0 <= left < r <= len(b)):
            raise ValueError("invalid B phone")
        if q not in VOWELS:
            if e - s != r - left or not np.array_equal(a[s:e], b[left:r]):
                raise ValueError("consonant is not bit-identical")
            nc += 1
    return nc, unmatched


def one(args):
    dest, row = args
    base = Path(dest)
    sid = row["id"]
    directory = base / "clips" / sid[:2]
    files = {
        k: directory / (sid + ext)
        for k, ext in [("a", "-A.flac"), ("b", "-B.flac"), ("label", ".json")]
    }
    src = Path(row["path"])
    ph = row["ph"]
    pa = np.array([[s, e] for _, s, e in ph])
    a, sr = sf.read(src, dtype="int16")
    if sr != SR or a.ndim != 1 or len(a) != row["n"]:
        raise ValueError("unexpected source audio")
    lab = files["label"]
    if lab.exists():
        info = json.loads(lab.read_text(encoding="utf8"))
        seg = info["segments_samples"]
        pb = np.array([p[3:] for p in info["phones_samples"]])
        b, s = sf.read(files["b"], dtype="int16")
        if (
            s != SR
            or flacmeta(files["a"]) != (len(a), row["pcm"])
            or info["source_pcm_md5"] != row["pcm"]
            or info["version"] != VERSION
        ):
            raise ValueError("resume integrity failed")
    else:
        rng = np.random.default_rng(int(sid[:16], 16))
        b, seg = render(a, ph, row["moras"], rng)
        pb = np.column_stack(
            [mapped_points(pa[:, 0], seg), mapped_points(pa[:, 1], seg, ends=True)]
        )
        directory.mkdir(parents=True, exist_ok=True)
        ap = files["a"].with_suffix(".part")
        shutil.copyfile(src, ap)
        ap.replace(files["a"])
        bp = files["b"].with_suffix(".part")
        sf.write(bp, b, SR, subtype="PCM_16", format="FLAC", compression_level=0.25)
        bp.replace(files["b"])
        disk, s = sf.read(files["b"], dtype="int16")
        if (
            s != sr
            or not np.array_equal(disk, b)
            or flacmeta(files["a"]) != (len(a), row["pcm"])
        ):
            raise ValueError("on-disk mismatch")
        b = disk
    nc, added = prove(a, b, ph, seg, pb)
    kk = Counter(s[0] for s in seg)
    removed = sum(s[2] - s[1] for s in seg if s[0] == "pause_delete")
    short = sum(1 for s in seg if s[0] == "vowel" and s[4] - s[3] < s[2] - s[1])
    if not lab.exists():
        info = {
            "version": VERSION,
            "id": sid,
            "teacher": "TIFA / phone_times (slice-relative)",
            "sample_rate": SR,
            "source_pcm_md5": row["pcm"],
            "source_id": row["source_id"],
            "a_frames": len(a),
            "b_frames": len(b),
            "segments_samples": seg,
            "phones_samples": [
                [q, s, e, int(left), int(r)] for (q, s, e), (left, r) in zip(ph, pb)
            ],
            "grid_step_samples": 441,
            "b_at_a_10ms_samples": dense(np.arange(0, len(a), 441), seg),
            "a_at_b_10ms_samples": dense(np.arange(0, len(b), 441), seg, True),
        }
        compact(lab, info)
    return {
        "id": sid,
        "split": "train",
        "source_id": row["source_id"],
        "source_md5": row["source_md5"],
        "source_pcm_md5": row["pcm"],
        "corpus": row["corpus"],
        "song_key": row["song_key"],
        **{k: v.relative_to(base).as_posix() for k, v in files.items()},
        "a_frames": len(a),
        "b_frames": len(b),
        "vowels_lengthened": kk["vowel"] - short,
        "vowels_shortened": short,
        "consonants_pcm_verified": nc,
        "pause_kind": next(
            (s[0] for s in seg if s[0].startswith("pause_")), "unchanged"
        ),
        "inserted_frames": added,
        "deleted_frames": removed,
    }


def build(base=DEST, workers=8, hours=52.5, limit=0):
    start = time.monotonic()
    base = Path(base)
    base.mkdir(exist_ok=True, parents=True)
    rows, rejected = candidates()
    eligible = sum(r["n"] for r in rows) / SR / 3600
    take = []
    frames = 0
    for r in rows:
        if (limit and len(take) >= limit) or frames >= hours * 3600 * SR:
            break
        take.append(r)
        frames += r["n"]
    print(
        f"eligible {len(rows)} / {eligible:.2f} unique hours; rendering {len(take)} / {frames / SR / 3600:.3f} unique hours",
        flush=True,
    )
    if not limit and frames / SR / 3600 < 49:
        raise RuntimeError(
            "Insufficient unique source hours; do not pad or count duplicate files"
        )
    if not limit and shutil.disk_usage(base).free < 24 * 2**30:
        raise RuntimeError("Insufficient free space")
    name = f"pilot-{limit}" if limit else "train"
    results = []
    bsum = 0
    with (
        (base / (name + ".partial.jsonl")).open("w", encoding="utf8") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for i, row in enumerate(
            pool.map(one, ((str(base), r) for r in take), chunksize=14), 1
        ):
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            results.append(row)
            bsum += row["b_frames"]
            if i % 1000 == 0:
                f.flush()
                print(
                    f"{i}/{len(take)}  B={bsum / SR / 3600:.2f} h  elapsed={time.monotonic() - start:.0f}s",
                    flush=True,
                )
    nz = bsum - sum(r["inserted_frames"] for r in results)
    summ = {
        "version": VERSION,
        "pairs": len(results),
        "unique_source_pcm": len({r["source_pcm_md5"] for r in results}),
        "unique_A_hours": frames / SR / 3600,
        "B_hours": bsum / SR / 3600,
        "B_hours_excluding_inserted_pauses": nz / SR / 3600,
        "inserted_pause_hours": (bsum - nz) / SR / 3600,
        "removed_pause_hours": sum(r["deleted_frames"] for r in results) / SR / 3600,
        "pause_counts": dict(Counter(r["pause_kind"] for r in results)),
        "corpora": dict(Counter(r["corpus"] for r in results)),
        "vowels_lengthened": sum(r["vowels_lengthened"] for r in results),
        "vowels_shortened": sum(r["vowels_shortened"] for r in results),
        "consonants_pcm_verified": sum(r["consonants_pcm_verified"] for r in results),
        "rejected": dict(rejected),
        "original_weights_or_datasets_modified": False,
    }
    if not limit and summ["B_hours_excluding_inserted_pauses"] <= 50:
        raise RuntimeError("Hour target not met")
    (base / (name + ".partial.jsonl")).replace(base / (name + ".jsonl"))
    dump(base / ("summary.json" if not limit else name + "-summary.json"), summ)
    print(summ, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--hours", type=float, default=52.5)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    build(args.out, args.workers, args.hours, args.limit)
