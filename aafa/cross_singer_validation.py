"""Match original, same-song recordings by singers absent from the AAFA training pool."""

from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from .synthetic_data import BASE, POOL
from .dataset import OUT, ROM, records, dump
from .features import SR, read
from .partial_audio import cosine, decode
from .robust_model import EditModel, Runtime
from .vowel_pause import origin, canon

VERSION = "strict-unseen-cross-singer-v1"


def singer(group):
    meta = ROM / "dataset" / "sliced" / "jsons" / (group + ".json")
    if not meta.is_file():
        return None
    source = Path(json.loads(meta.read_text(encoding="utf-8-sig"))["source"]["path"])
    parts, lower = source.parts, [part.lower() for part in source.parts]
    if "japanese" in lower:
        name = next((part for part in parts if part.startswith("JA-")), None)
        return name.casefold() if name else None
    if "my_idol_songs" in lower:
        return source.stem.split("-", 1)[0].casefold() if "-" in source.stem else None
    if "web_song" in lower:
        stem = re.sub(r"(?i)[ _.-]*(?:dry|vocals?)(?:[ _.-]*only)?$", "", source.stem)
        stem = re.split(r"(?i)[ _-]+vocals?\b", stem, maxsplit=1)[0]
        fields = re.split(r"\s+[-–—]\s+", stem, maxsplit=1)
        return (
            unicodedata.normalize("NFKC", fields[1]).casefold().strip()
            if len(fields) > 1
            else None
        )
    return None


def find_pairs():
    pool = list(records(BASE / POOL))
    train_ids = {r["source_id"] for r in pool}
    train_md5 = {r["source_md5"] for r in pool}
    train_songs = {r["song_key"] for r in pool}
    train_singers = {
        who for r in pool if (who := singer(r["source_id"].split("/", 1)[0]))
    }
    held = {
        canon(r["song"]) for r in records(OUT / "pairs.jsonl") if r["split"] != "train"
    }
    groups, rejected = defaultdict(dict), Counter()
    manifest = ROM / "pipeline_artifacts" / "dual_ctc"
    for filename in ("train.jsonl", "dev.jsonl"):
        for row in records(manifest / filename):
            if row["id"] in train_ids:
                rejected["training_clip"] += 1
                continue
            meta = ROM / "dataset" / "sliced" / "jsons" / (row["song"] + ".json")
            if not meta.is_file():
                rejected["missing_metadata"] += 1
                continue
            try:
                family, md5, key, display = origin(row["song"])
                voice = singer(row["song"])
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                rejected["bad_metadata"] += 1
                continue
            if not family or not voice or not md5:
                rejected["unknown_singer"] += 1
                continue
            if md5 in train_md5:
                rejected["training_recording"] += 1
                continue
            if key in train_songs or key in held or canon(display) in held:
                rejected["training_or_test_song"] += 1
                continue
            if voice in train_singers:
                rejected["training_singer"] += 1
                continue
            phones, times, audio = (
                tuple(row["phones"]),
                row["phone_times"],
                Path(row["audio"]),
            )
            if len(phones) < 10 or len(phones) != len(times) or not audio.is_file():
                rejected["invalid_labels"] += 1
                continue
            if any(a[1] > b[0] + 0.0001 for a, b in zip(times, times[1:])):
                rejected["overlapping_labels"] += 1
                continue
            if not 2 < sf.info(audio).duration < 20:
                rejected["duration"] += 1
                continue
            groups[key, phones].setdefault(
                md5,
                {
                    "id": row["id"],
                    "song_key": key,
                    "song": display or key,
                    "singer": voice,
                    "md5": md5,
                    "audio": str(audio),
                    "phones": phones,
                    "times": times,
                    "family": family,
                },
            )
    possible = []
    for (key, _), recordings in groups.items():
        for a, b in combinations(recordings.values(), 2):
            if a["singer"] == b["singer"]:
                continue
            clip_ids = sorted((a["id"], b["id"]))
            pid = hashlib.sha256(
                f"{VERSION}:{key}:{clip_ids[0]}:{clip_ids[1]}".encode()
            ).hexdigest()[:18]
            possible.append(
                {"id": pid, "song_key": key, "song": a["song"], "a": a, "b": b}
            )
    selected = list({row["id"]: row for row in possible}.values())
    selected.sort(key=lambda row: hashlib.sha256(row["id"].encode()).digest())
    return selected, train_singers, rejected


def score_pair(axis_a, axis_b, a, b):
    anchors = []
    for ta, tb in zip(a["times"], b["times"], strict=True):
        a0, a1 = ta
        b0, b1 = tb
        margin = min(
            round(0.03 * SR), round((a1 - a0) * SR / 4), round((b1 - b0) * SR / 4)
        )
        if margin > 0:
            anchors.extend(
                (
                    (a0 + margin / SR, b0 + margin / SR),
                    (a1 - margin / SR, b1 - margin / SR),
                )
            )
    points = np.asarray(anchors)
    pred_b, _ = axis_a.query(points[:, 0])
    pred_a, _ = axis_b.query(points[:, 1])

    def measure(error):
        valid = np.isfinite(error)
        return {
            "n": len(error),
            "coverage": float(valid.mean()),
            "hit50": float(np.mean(valid & (error <= 50))),
            "mae_ms": float(np.mean(error[valid])) if valid.any() else None,
        }

    return measure(np.abs(pred_b - points[:, 1]) * 1000), measure(
        np.abs(pred_a - points[:, 0]) * 1000
    )


def macro(rows, method, direction, field):
    by_song = defaultdict(list)
    for row in rows:
        value = row[method][direction][field]
        if value is not None:
            by_song[row["song_key"]].append(value)
    return (
        float(np.mean([np.mean(values) for values in by_song.values()]))
        if by_song
        else None
    )


def run(device="cuda", out=None, checkpoint_path=None):
    output = Path(out or OUT / "strict_unseen_cross_singer")
    output.mkdir(exist_ok=True, parents=True)
    selected, trained_singers, rejected = find_pairs()
    checkpoint_path = Path(
        checkpoint_path or OUT / "aafa_dual_cvec" / "best.pt"
    ).resolve(strict=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = EditModel(device, "dual-cvec")
    model.restore(checkpoint)
    model.eval()
    runtime = Runtime(device, model, acceleration="torch", teacher_cache=True)
    details = []
    for pair in tqdm(
        selected,
        desc="Unseen singers, same song",
        unit="pair",
        ascii=True,
        dynamic_ncols=True,
        mininterval=0.8,
    ):
        a, b = pair["a"], pair["b"]
        wave_a, wave_b = read(a["audio"]), read(b["audio"])
        fa = runtime.fs.get({"path": a["audio"]}, "cvec", device_output=True)
        fb = runtime.fs.get({"path": b["audio"]}, "cvec", device_output=True)
        axis_a, axis_b = runtime.align(
            type("Encoded", (), {"cvec": fa})(),
            type("Encoded", (), {"cvec": fb, "mel": None})(),
        )
        cv = cosine(fa.x.float().cpu().numpy(), fb.x.float().cpu().numpy())
        cv_a, cv_b = decode(cv, fa.t, fb.t)
        aa, ab = score_pair(axis_a, axis_b, a, b)
        ca, cb = score_pair(cv_a, cv_b, a, b)
        details.append(
            {
                "id": pair["id"],
                "song_key": pair["song_key"],
                "song": pair["song"],
                "singer_a": a["singer"],
                "singer_b": b["singer"],
                "family_a": a["family"],
                "family_b": b["family"],
                "md5_a": a["md5"],
                "md5_b": b["md5"],
                "phones": len(a["phones"]),
                "duration_a_s": len(wave_a) / SR,
                "duration_b_s": len(wave_b) / SR,
                "aafa": {"a_to_b": aa, "b_to_a": ab},
                "cvec_dtw": {"a_to_b": ca, "b_to_a": cb},
            }
        )
    summary = {
        method: {
            direction: {
                field: macro(details, method, direction, field)
                for field in ("hit50", "coverage", "mae_ms")
            }
            for direction in ("a_to_b", "b_to_a")
        }
        for method in ("aafa", "cvec_dtw")
    }
    report = {
        "version": VERSION,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "candidate_pairs": len(selected),
        "evaluated_pairs": len(details),
        "unseen_songs": len({r["song_key"] for r in details}),
        "unseen_singers": sorted(
            {r[k] for r in details for k in ("singer_a", "singer_b")}
        ),
        "singers_seen_in_training": sorted(trained_singers),
        "source_recordings": len({r[k] for r in details for k in ("md5_a", "md5_b")}),
        "training_overlap": 0,
        "model_inputs": "two untouched original recordings, dual ContentVec",
        "lyrics_or_singer_ids_passed_to_alignment": False,
        "reference": "TIFA boundaries on exact matched phone sequences",
        "rejected": dict(rejected),
        "summary": summary,
        "pairs": details,
    }
    dump(output / "report.json", report)
    lines = [
        "# 未见歌手、未见歌曲的原始录音直接匹配",
        "",
        f"严格配对 {len(details)} 段同歌双人短句，{report['unseen_songs']} 首歌，{report['source_recordings']} 条独立完整录音。",
        f"演唱者 {len(report['unseen_singers'])} 位，均未出现在合成训练来源中。模型只听未经修改的原始 A/B 音频。",
        "没有提供歌词、演唱者 ID 或人工时间映射。评分参照两边各自的 TIFA 音素边界。",
        "",
        "| 方法 | 方向 | hit@50ms（曲目等权） | 覆盖率 | MAE（ms） |",
        "|---|---|---:|---:|---:|",
    ]
    for method, label in (("aafa", "AAFA"), ("cvec_dtw", "ContentVec + DTW")):
        for direction, title in (("a_to_b", "A→B"), ("b_to_a", "B→A")):
            value = summary[method][direction]
            lines.append(
                f"| {label} | {title} | {value['hit50']:.1%} | {value['coverage']:.1%} | {value['mae_ms']:.1f} |"
            )
    lines += [
        "",
        "多段短句可能共用同一对完整录音。短句数不等于独立歌手或歌曲数。逐配对结果保存在 report.json。",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines), flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, default=OUT / "strict_unseen_cross_singer")
    parser.add_argument(
        "--checkpoint", type=Path, default=OUT / "aafa_dual_cvec" / "best.pt"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.device, args.out, args.checkpoint)


if __name__ == "__main__":
    main()
