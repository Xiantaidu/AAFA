"""Song-disjoint real-take alignment pairs drawn only from the established synthetic-training pool."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import soundfile as sf
from .synthetic_data import BASE, POOL
from .dataset import OUT, ROM, dump, records
from .features import SR
from .vowel_pause import canon, origin

OUTPUT = BASE / "real_take_pairs_v2"
VERSION = "real-take-pairs-v2"
VALID_FRACTION = 0.20
PAIRS_PER_SONG = 20


def find(parent, item):
    parent.setdefault(item, item)
    if parent[item] != item:
        parent[item] = find(parent, parent[item])
    return parent[item]


def union(parent, left, right):
    a, b = find(parent, left), find(parent, right)
    if a != b:
        parent[max(a, b)] = min(a, b)


def samples(seconds):
    return int(round(float(seconds) * SR))


def build():
    pool = list(records(BASE / POOL))
    pool_by_id = {r["source_id"]: r for r in pool}
    held_keys = {
        canon(p["song"]) for p in records(OUT / "pairs.jsonl") if p["split"] != "train"
    }
    groups = defaultdict(dict)
    reject = Counter()
    source_song = {}
    parent = {}
    manifest = ROM / "pipeline_artifacts" / "dual_ctc"
    for filename in ("train.jsonl", "dev.jsonl"):
        for row in records(manifest / filename):
            if row["id"] not in pool_by_id:
                continue
            ref = pool_by_id[row["id"]]
            family, md5, key, display = origin(row["song"])
            if (
                not family
                or not md5
                or not key
                or ref["source_md5"] != md5
                or ref["song_key"] != key
            ):
                reject["source_identity"] += 1
                continue
            if key in held_keys or canon(display) in held_keys:
                reject["heldout_song"] += 1
                continue
            phones = tuple(row["phones"])
            times = row["phone_times"]
            path = Path(row["audio"])
            if len(phones) < 10 or len(phones) != len(times) or not path.is_file():
                reject["invalid_labels_or_missing"] += 1
                continue
            if (
                not 1.5 < float(row["duration"]) < 20
                or sf.info(path).frames / sf.info(path).samplerate > 24
            ):
                reject["duration"] += 1
                continue
            if any(a[1] > b[0] + 0.0001 for a, b in zip(times, times[1:])):
                reject["overlap"] += 1
                continue
            record = {
                "row": row,
                "family": family,
                "md5": md5,
                "key": key,
                "display": display,
                "path": str(path),
            }
            groups[key, phones].setdefault(md5, record)
            source_song.setdefault(md5, key)
            find(parent, key)
    for values in groups.values():
        recordings = list(values.values())
        for i, left in enumerate(recordings):
            for right in recordings[i + 1 :]:
                union(parent, left["key"], right["key"])
    roots = defaultdict(set)
    for key in list(parent):
        roots[find(parent, key)].add(key)
    split_by_root = {
        root: (
            "valid"
            if int(hashlib.sha256((VERSION + "|" + root).encode()).hexdigest()[:8], 16)
            / 2**32
            < VALID_FRACTION
            else "train"
        )
        for root in roots
    }
    candidates = defaultdict(list)
    for (key, phones), values in groups.items():
        recordings = sorted(values.values(), key=lambda r: (r["md5"], r["row"]["id"]))
        if len(recordings) < 2:
            continue
        split = split_by_root[find(parent, key)]
        candidates[split, key, phones] = [
            (left, right)
            for i, left in enumerate(recordings)
            for right in recordings[i + 1 :]
            if len(left["row"]["phone_times"]) == len(right["row"]["phone_times"])
        ]
    rows = []
    seen_pair_ids = set()
    for (split, key, phones), variants in sorted(
        candidates.items(),
        key=lambda item: hashlib.sha256(f"{VERSION}:{item[0]}".encode()).digest(),
    ):
        choices = sorted(
            variants,
            key=lambda v: hashlib.sha256(
                f"{VERSION}:{key}:{v[0]['md5']}:{v[1]['md5']}".encode()
            ).digest(),
        )
        accepted = 0
        for left, right in choices:
            a, b = left["row"], right["row"]
            pa = []
            segments = []
            cursor_a = cursor_b = 0
            valid = True
            for index, (phone, ta, tb) in enumerate(
                zip(phones, a["phone_times"], b["phone_times"], strict=True)
            ):
                a0, a1 = samples(ta[0]), samples(ta[1])
                b0, b1 = samples(tb[0]), samples(tb[1])
                if a0 < cursor_a or b0 < cursor_b or a1 <= a0 or b1 <= b0:
                    valid = False
                    break
                if a0 > cursor_a or b0 > cursor_b:
                    segments.append(["unknown_gap", cursor_a, a0, cursor_b, b0, -2])
                segments.append(["real_phone", a0, a1, b0, b1, index])
                pa.append([phone, a0, a1, b0, b1])
                cursor_a, cursor_b = a1, b1
            if not valid:
                reject["pair_timeline"] += 1
                continue
            length_a = samples(sf.info(left["path"]).duration)
            length_b = samples(sf.info(right["path"]).duration)
            if length_a < cursor_a or length_b < cursor_b:
                reject["out_of_audio"] += 1
                continue
            if length_a > cursor_a or length_b > cursor_b:
                segments.append(
                    ["unknown_gap", cursor_a, length_a, cursor_b, length_b, -2]
                )
            pid = hashlib.sha256(
                f"{VERSION}|{left['row']['id']}|{right['row']['id']}".encode()
            ).hexdigest()[:20]
            if pid in seen_pair_ids:
                continue
            rows.append(
                {
                    "id": pid,
                    "split": split,
                    "song_key": key,
                    "song": left["display"] or key,
                    "corpus_a": left["family"],
                    "corpus_b": right["family"],
                    "a_path": left["path"],
                    "b_path": right["path"],
                    "a_feature_path": pool_by_id[a["id"]]["a"],
                    "b_feature_path": pool_by_id[b["id"]]["a"],
                    "a_id": a["id"],
                    "b_id": b["id"],
                    "a_source_md5": left["md5"],
                    "b_source_md5": right["md5"],
                    "a_duration_s": a["duration"],
                    "b_duration_s": b["duration"],
                    "sample_rate": SR,
                    "phones_samples": pa,
                    "segments_samples": segments,
                }
            )
            seen_pair_ids.add(pid)
            accepted += 1
            if accepted >= PAIRS_PER_SONG:
                break
    rows.sort(key=lambda r: r["id"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid"):
        path = OUTPUT / (split + ".jsonl")
        temp = path.with_suffix(".partial")
        with temp.open("w", encoding="utf8") as f:
            for row in rows:
                if row["split"] == split:
                    f.write(
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
        temp.replace(path)
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["split"] == "valid"]
    assert not {r["song_key"] for r in train} & {r["song_key"] for r in valid}
    assert not {r[f"{s}_source_md5"] for r in train for s in ("a", "b")} & {
        r[f"{s}_source_md5"] for r in valid for s in ("a", "b")
    }
    base_test = {
        p[k]["source_md5"]
        for p in records(OUT / "pairs.jsonl")
        if p["split"] != "train"
        for k in ("a", "b")
    }
    assert not base_test & {r[f"{s}_source_md5"] for r in rows for s in ("a", "b")}
    pooled_pair_clip_count = sum(
        1 for r in rows for side in ("a", "b") if r[f"{side}_id"] in pool_by_id
    )
    summary = {
        "version": VERSION,
        "total_pairs": len(rows),
        "by_split": dict(Counter(r["split"] for r in rows)),
        "song_keys_by_split": {
            s: len({r["song_key"] for r in rows if r["split"] == s})
            for s in ("train", "valid")
        },
        "recordings_by_split": {
            s: len(
                {
                    r[f"{k}_source_md5"]
                    for r in rows
                    if r["split"] == s
                    for k in ("a", "b")
                }
            )
            for s in ("train", "valid")
        },
        "source_clip_overlap_with_synthetic_training": pooled_pair_clip_count,
        "song_overlap_between_splits": 0,
        "recording_overlap_between_splits": 0,
        "base_test_recording_overlap": 0,
        "pairs_per_song_cap": PAIRS_PER_SONG,
        "candidate_groups": len(candidates),
        "rejected": dict(reject),
        "corpora": dict(Counter(f"{r['corpus_a']}->{r['corpus_b']}" for r in rows)),
        "supervision": "Exact same phone sequence across independent recordings. TIFA phone intervals are matched. Unlabelled leading, trailing and between-phone intervals are unknown, excluded from match and support losses.",
        "validation_caveat": "Real takes were included individually in synthetic pretraining. The paired-task split is song-disjoint, but this measures new real-pair supervision rather than unseen raw waveforms.",
    }
    dump(OUTPUT / "summary.json", summary)
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    build()
