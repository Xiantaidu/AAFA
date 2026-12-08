"""Build song-disjoint pairs. All real timing references come from the TIFA teacher."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations, product
from pathlib import Path
import hashlib
import json
import os
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ROM = Path(os.environ.get("AAFA_SOURCE_DATA_ROOT", ROOT / "dataset" / "source"))
TEACHER = "tifa_output/phone_times"


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)


def records(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def mkanchors(a, b, i, j, n, ca, cb):
    values = defaultdict(set)
    for x, y in zip(a["phone_times"][i : i + n], b["phone_times"][j : j + n]):
        for u, v in zip(x, y):
            if ca[0] + 0.015 < u < ca[1] - 0.015 and cb[0] + 0.015 < v < cb[1] - 0.015:
                values[round(u - ca[0], 6)].add(round(v - cb[0], 6))
    # Adjacent spans duplicate boundaries. Exclude one-to-many ambiguous points.
    result = []
    for u, vs in sorted(values.items()):
        if len(vs) == 1:
            v = next(iter(vs))
            if not result or v >= result[-1][1]:
                result.append([u, v])
    return result


def ref(row, crop):
    return {
        "path": row["audio"],
        "crop": [round(t, 6) for t in crop],
        "id": row["id"],
        "source_md5": row["_md5"],
        "voice": row["_voice"],
        "style": row["_style"],
    }


def pair(a, b, i, j, n, crop):
    def spans(r, k):
        return (
            [r["phone_times"][k][0], r["phone_times"][k + n - 1][1]]
            if crop
            else [0.0, r["duration"]]
        )

    ca, cb = spans(a, i), spans(b, j)
    anchor = mkanchors(a, b, i, j, n, ca, cb)
    if len(anchor) < 5 or min(ca[1] - ca[0], cb[1] - cb[0]) < 1.0:
        return None
    key = "|".join((a["id"], b["id"], str(i), str(j), str(n)))
    return {
        "id": hashlib.sha256(key.encode()).hexdigest()[:16],
        "song": a["_piece"],
        "kind": "cross_phrase" if crop else "full",
        "teacher": TEACHER,
        "a": ref(a, ca),
        "b": ref(b, cb),
        "anchors": anchor,
    }


def unique(seq, sub):
    return (
        sum(seq[i : i + len(sub)] == sub for i in range(len(seq) - len(sub) + 1)) == 1
    )


def build(rom=ROM, out=OUT):
    rom = Path(rom)
    out = Path(out)
    by = defaultdict(list)
    heart = defaultdict(list)
    cache = {}
    pairs = []
    count = Counter()
    for file in ("train.jsonl", "dev.jsonl"):
        for r in records(rom / "pipeline_artifacts" / "dual_ctc" / file):
            count["rows"] += 1
            if (rom / "dataset" / "tifa_output") not in Path(r["textgrid"]).parents:
                continue
            count["teacher_rows"] += 1
            s = r["song"]
            if not re.fullmatch(r"\d+_[0-9a-fA-F]+", s):
                continue
            if s not in cache:
                p = rom / "dataset" / "sliced" / "jsons" / (s + ".json")
                cache[s] = None
                if not p.is_file():
                    continue
                source = json.loads(p.read_text(encoding="utf-8-sig"))["source"]
                sp = Path(source["path"])
                parts = sp.parts
                if (
                    len(parts) < 5
                    or not parts[-5].startswith("JA-")
                    or parts[-2] == "Paired_Speech_Group"
                ):
                    continue
                voice, tech, piece, style, num = parts[-5:]
                cache[s] = (
                    voice,
                    tech,
                    unicodedata.normalize("NFKC", piece).casefold().strip(),
                    style,
                    num,
                    source["md5"],
                )
            if not cache[s]:
                continue
            voice, tech, piece, style, num, md = cache[s]
            m = tuple(r["mora"])
            ph = tuple(r["phones"])
            times = r["phone_times"]
            if (
                not md
                or len(ph) < 6
                or len(m) != len(r["mora_times"])
                or len(ph) != len(times)
                or not Path(r["audio"]).is_file()
            ):
                continue
            if any(not (0 <= a < b <= r["duration"] + 0.012) for a, b in times) or any(
                v[0] < u[1] - 0.002 for u, v in zip(times, times[1:])
            ):
                continue
            r.update(_voice=voice, _tech=tech, _piece=piece, _style=style, _md5=md)
            if piece == "heartful song":
                heart[voice].append(r)
                continue
            if len(m) >= 6:
                by[voice, piece, num, m, ph].append(r)
    for group in by.values():
        group.sort(key=lambda r: r["id"])
        for a, b in combinations(group, 2):
            if a["_md5"] == b["_md5"] or (a["_tech"], a["_style"]) == (
                b["_tech"],
                b["_style"],
            ):
                continue
            p = pair(a, b, 0, 0, len(a["phones"]), False)
            if p:
                pairs.append(p)
    for v, w in combinations(sorted(heart), 2):
        for a, b in product(heart[v], heart[w]):
            if a["_md5"] == b["_md5"]:
                continue
            x, y = a["phones"], b["phones"]
            for i, j, n in sorted(
                SequenceMatcher(None, x, y, autojunk=False).get_matching_blocks(),
                key=lambda z: -z.size,
            ):
                sub = x[i : i + n]
                if (
                    n < 12
                    or len(set(sub)) < 5
                    or not (unique(x, sub) and unique(y, sub))
                ):
                    continue
                p = pair(a, b, i, j, n, True)
                if p:
                    pairs.append(p)
                    break
    songs = sorted(
        {p["song"] for p in pairs if p["kind"] == "full"},
        key=lambda k: hashlib.sha256(("AAFA-v1|" + k).encode()).digest(),
    )
    k = max(1, round(len(songs) * 0.15))
    splits = {
        s: ("valid" if i < k else "test" if i < 2 * k else "train")
        for i, s in enumerate(songs)
    }
    splits["heartful song"] = "cross"
    seen = {}
    for p in pairs:
        p["split"] = sp = splits[p["song"]]
        for c in (p["a"], p["b"]):
            if seen.setdefault(c["source_md5"], sp) != sp:
                raise ValueError("Source recording crosses splits")
    out.mkdir(parents=True, exist_ok=True)
    pairs.sort(key=lambda p: p["id"])
    assert len({p["id"] for p in pairs}) == len(pairs)
    with (out / "pairs.jsonl").open("w", encoding="utf8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    summary = {
        "source_counts": dict(count),
        "reference": TEACHER,
        "selection": "Exact teacher phone+mora sequence and recording metadata; cross: unique >=12-phone shared subsequence, cropped, endpoints excluded. No GTSinger timing files read.",
        "pairs": dict(Counter(p["split"] for p in pairs)),
        "songs": splits,
    }
    dump(out / "dataset.json", summary)
    print("pairs", summary["pairs"], "teacher", dict(count), flush=True)
    return pairs


if __name__ == "__main__":
    build()
