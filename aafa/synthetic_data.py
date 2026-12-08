"""Build a finite synthetic vocal-edit pool and a reproducible rotating curriculum."""

from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random
from .dataset import ROOT, records, dump

BASE = ROOT / "dataset" / "vowel_pause_v2"
POOL = "copyvocal_pool.jsonl"
SEED = 2711
QUOTAS = {
    "gap_only": 2000,
    "unchanged": 4000,
    "pause_delete": 1200,
    "pause_extend": 1000,
    "pause_new": 1400,
    "pause_edge": 400,
}


def rank(seed, text):
    return hashlib.sha256(f"cv1|{seed}|{text}".encode()).hexdigest()


def bucket(row):
    return "gap_only" if row.get("variant") == "gap_only" else row["pause_kind"]


def elsewhere(ops):
    gaps = [s for s in ops if s[0].startswith("pause_")]
    vowels = [s[-1] for s in ops if s[0] == "vowel"]
    return bool(vowels) and all(
        any(i not in (g[-1], g[-1] + 1) for i in vowels)
        for g in gaps
        if g[0] != "pause_edge"
    )


def write_rows(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def schedule(pool, epoch=0, seed=SEED, smoke=False):
    if epoch < 0:
        raise ValueError("negative epoch")
    groups = defaultdict(list)
    for row in pool:
        groups[bucket(row)].append(row)
    selected = []
    for key, size in QUOTAS.items():
        group = sorted(groups[key], key=lambda r: rank(seed, r["id"]))
        k = size // 200 if smoke else size
        if len(group) < k:
            raise ValueError(f"Insufficient {key}: {len(group)} < {k}")
        off = epoch * k % len(group)
        selected.extend(group[(off + i) % len(group)] for i in range(k))
    random.Random(f"cv-order:{seed}:{epoch}").shuffle(selected)
    return selected


def prepare(base=BASE):
    base = Path(base)
    groups = defaultdict(list)
    input_rows = list(records(base / "train_all.jsonl"))
    seen = set()
    for row in input_rows:
        if row["id"] in seen or row["split"] != "train":
            raise ValueError("duplicate/non-training ID")
        seen.add(row["id"])
        key = bucket(row)
        if key not in QUOTAS:
            raise ValueError(key)
        if key == "gap_only":
            if (
                row["vowels_lengthened"] + row["vowels_shortened"]
                or not row["deleted_frames"]
            ):
                raise ValueError("not a pure shortened gap")
        elif key != "unchanged" and not elsewhere(
            json.loads((base / row["label"]).read_text(encoding="utf8"))[
                "segments_samples"
            ]
        ):
            continue
        elif row["vowels_lengthened"] + row["vowels_shortened"] <= 0:
            raise ValueError("missing vowel edit")
        groups[key].append(row)
    groups["gap_only"] = sorted(groups["gap_only"], key=lambda r: rank(SEED, r["id"]))[
        : QUOTAS["gap_only"]
    ]
    pool = sorted(
        (row for rows in groups.values() for row in rows), key=lambda r: r["id"]
    )
    first = schedule(pool)
    write_rows(base / POOL, pool)
    write_rows(base / "copyvocal_epoch_01.jsonl", first)
    s = {
        "counts_per_epoch": dict(Counter(map(bucket, first))),
        "pool_counts": dict(Counter(map(bucket, pool))),
        "pool_pairs": len(pool),
        "pool_student_hours": sum(r["b_frames"] for r in pool) / 44100 / 3600,
        "epoch_student_hours": sum(r["b_frames"] for r in first) / 44100 / 3600,
        "pool_sha256": hashlib.sha256((base / POOL).read_bytes()).hexdigest(),
        "first_epoch_pairs": len(first),
        "unique_first_epoch_pairs": len({r["id"] for r in first}),
        "clock": "A=teacher; B=student; map teacher times to student source times",
    }
    dump(base / "copyvocal_mix.json", s)
    print(s, flush=True)
    return s


if __name__ == "__main__":
    prepare()
