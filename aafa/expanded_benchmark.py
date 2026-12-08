"""Held-out extra/missing-singing evaluation across all pairs and several distinct edit sites."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm
from .dataset import OUT, ROM, records, dump
from .synthetic_data import BASE, POOL
from .features import SR, read
from .robust_model import EditModel, Runtime, checkpoint_features
from .voiced_edits import units_from_phones, edit_wave
from .voiced_benchmark import eval_case
from .vowel_pause import canon, origin

VERSION = "extra-missing-expanded-v1"
UNSEEN_VERSION = "unseen-song-extra-missing-v1"
UNSEEN_PAIR_VERSION = "unseen-song-paired-extra-missing-v1"


def held_pairs():
    pairs = [
        p
        for p in records(OUT / "pairs.jsonl")
        if p["split"] == "test" and p["kind"] == "full"
    ]
    pool = list(records(BASE / POOL))
    used = {p["source_id"] for p in pool}
    hashes = {p["source_md5"] for p in pool}
    if any(
        p[k]["id"] in used or p[k]["source_md5"] in hashes
        for p in pairs
        for k in ("a", "b")
    ):
        raise ValueError("Held-out recording leaked into training")
    need = {p[k]["id"] for p in pairs for k in ("a", "b")}
    labels = {}
    for file in ("train.jsonl", "dev.jsonl"):
        for r in records(ROM / "pipeline_artifacts" / "dual_ctc" / file):
            if r["id"] in need:
                labels[r["id"]] = r
    for p in pairs:
        a, b = (labels[p[k]["id"]] for k in ("a", "b"))
        if a["phones"] != b["phones"]:
            raise ValueError("Different phone sequences")
        p = dict(p)
        p["units"] = units_from_phones(
            [
                [
                    q,
                    *[round((s - p["a"]["crop"][0]) * SR) for s in ta],
                    *[round((s - p["b"]["crop"][0]) * SR) for s in tb],
                ]
                for q, ta, tb in zip(
                    a["phones"], a["phone_times"], b["phone_times"], strict=True
                )
            ],
            SR,
        )
        yield p


def following_anchor(anchors, cut, sr):
    if not len(anchors):
        return False
    t = np.asarray(anchors)[:, 1] * sr
    return bool(np.any((t > cut + 0.015 * sr) & (t < cut + sr)))


def choose_sites(w, units, anchors, key, limit):
    """Different positions/durations; eligibility is fixed before inference and never score-selected."""
    candidates = [
        u
        for u in units
        if 0.18 * SR <= min(u.a1 - u.a0, u.b1 - u.b0)
        and max(u.a1 - u.a0, u.b1 - u.b0) < 0.9 * SR
        and u.b0 > 0.45 * SR
        and u.b1 < len(w) - 0.55 * SR
        and np.mean(w[u.b0 : u.b1] ** 2) > 1e-5
        and following_anchor(anchors, u.b0, SR)
        and following_anchor(anchors, u.b1, SR)
    ]

    def rank(u, tag):
        return hashlib.sha256(
            f"{VERSION}:{key}:{tag}:{u.b0}:{u.b1}".encode()
        ).hexdigest()

    eligible = []
    for u in candidates:
        donors = [
            v
            for v in candidates
            if (v.b1 + 0.07 * SR < u.b0 or u.b1 + 0.07 * SR < v.b0)
            and u.name != v.name
            and u.name not in v.name
            and v.name not in u.name
        ]
        if donors:
            eligible.append((u, min(donors, key=lambda v: rank(v, str(u)))))
    # Spread target sites; nested/overlapping variants do not count as separate locations.
    chosen = []
    for lo, hi in ((0.18, 0.35), (0.35, 0.6), (0.6, 0.9)):
        group = sorted(
            (p for p in eligible if lo <= (p[0].b1 - p[0].b0) / SR < hi),
            key=lambda p: rank(p[0], "target"),
        )
        for pair in group:
            u = pair[0]
            if all(u.b1 <= x[0].b0 or u.b0 >= x[0].b1 for x in chosen):
                chosen.append(pair)
                break
        if len(chosen) >= limit:
            break
    for pair in sorted(eligible, key=lambda p: rank(p[0], "fill")):
        if len(chosen) >= limit:
            break
        u = pair[0]
        if all(u.b1 <= x[0].b0 or u.b0 >= x[0].b1 for x in chosen):
            chosen.append(pair)
    return sorted(chosen, key=lambda p: p[0].b0)


def unseen_songs(max_songs=0, sites=2):
    """Select complete songs with no training-pool recording, clip, or song-key overlap."""
    pool = list(records(BASE / POOL))
    train_ids = {r["source_id"] for r in pool}
    train_md5 = {r["source_md5"] for r in pool}
    train_keys = {r["song_key"] for r in pool}
    prior_keys = {
        canon(p["song"]) for p in records(OUT / "pairs.jsonl") if p["split"] != "train"
    }
    grouped = defaultdict(list)
    manifest_dir = ROM / "pipeline_artifacts" / "dual_ctc"
    for filename in ("train.jsonl", "dev.jsonl"):
        for row in records(manifest_dir / filename):
            if row["id"] in train_ids or not Path(row["audio"]).is_file():
                continue
            try:
                family, md5, key, display = origin(row["song"])
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
            if (
                not family
                or not md5
                or not key
                or key in train_keys
                or key in prior_keys
                or md5 in train_md5
            ):
                continue
            if not 1.5 < float(row["duration"]) < 20 or len(row["phones"]) != len(
                row["phone_times"]
            ):
                continue
            grouped[key].append((row, family, md5, display))

    selected = []
    selected_md5 = set()
    for key, rows in grouped.items():
        rows.sort(
            key=lambda item: hashlib.sha256(
                f"{UNSEEN_VERSION}:{item[0]['id']}".encode()
            ).digest()
        )
        for row, family, md5, display in rows:
            if md5 in selected_md5:
                continue
            waveform = read(row["audio"])
            phones = [
                [q, round(a * SR), round(b * SR), round(a * SR), round(b * SR)]
                for q, (a, b) in zip(row["phones"], row["phone_times"], strict=True)
            ]
            anchors = [
                [round(t * SR) / SR, round(t * SR) / SR]
                for _, span in zip(row["phones"], row["phone_times"], strict=True)
                for t in span
            ]
            units = units_from_phones(phones, SR)
            picks = choose_sites(waveform, units, anchors, key, sites)
            if len(picks) < sites:
                continue
            selected.append(
                {
                    "id": row["id"],
                    "song": display or key,
                    "song_key": key,
                    "corpus": family,
                    "source_md5": md5,
                    "audio": row["audio"],
                    "wave": waveform,
                    "anchors": anchors,
                    "picks": picks,
                }
            )
            selected_md5.add(md5)
            break
    selected.sort(
        key=lambda row: hashlib.sha256(
            f"{UNSEEN_VERSION}:{row['song_key']}".encode()
        ).digest()
    )
    return selected if not max_songs else selected[:max_songs]


def unseen_recording_pairs(max_pairs_per_song=3, sites=2):
    """Exact-phoneme real recordings from complete song keys excluded from AAFA training."""
    pool = list(records(BASE / POOL))
    train_ids = {r["source_id"] for r in pool}
    train_md5 = {r["source_md5"] for r in pool}
    train_keys = {r["song_key"] for r in pool}
    prior_keys = {
        canon(p["song"]) for p in records(OUT / "pairs.jsonl") if p["split"] != "train"
    }
    groups = defaultdict(list)
    manifest_dir = ROM / "pipeline_artifacts" / "dual_ctc"
    for filename in ("train.jsonl", "dev.jsonl"):
        for row in records(manifest_dir / filename):
            if row["id"] in train_ids or not Path(row["audio"]).is_file():
                continue
            try:
                family, md5, key, display = origin(row["song"])
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
            if (
                not family
                or not md5
                or not key
                or key in train_keys
                or key in prior_keys
                or md5 in train_md5
            ):
                continue
            if len(row["phones"]) < 10 or len(row["phones"]) != len(row["phone_times"]):
                continue
            if not 2 < float(row["duration"]) < 20:
                continue
            info = sf.info(row["audio"])
            if info.frames / info.samplerate > 24:
                continue
            times = row["phone_times"]
            if any(a[1] > b[0] + 0.0001 for a, b in zip(times, times[1:])):
                continue
            groups[(key, tuple(row["phones"]))].append((row, family, md5, display))

    by_song = defaultdict(list)
    for (key, _phones), rows in groups.items():
        recordings = sorted(
            {item[2]: item for item in rows}.values(), key=lambda x: x[2]
        )
        for a, b in combinations(recordings, 2):
            row_a, family_a, md5_a, display_a = a
            row_b, family_b, md5_b, display_b = b
            pair_id = hashlib.sha256(
                f"{UNSEEN_PAIR_VERSION}:{row_a['id']}:{row_b['id']}".encode()
            ).hexdigest()[:20]
            by_song[key].append(
                {
                    "id": pair_id,
                    "song_key": key,
                    "song": display_a or display_b or key,
                    "corpus_a": family_a,
                    "corpus_b": family_b,
                    "md5_a": md5_a,
                    "md5_b": md5_b,
                    "a": row_a,
                    "b": row_b,
                }
            )

    selected, used_md5 = [], set()
    for key, candidates in sorted(
        by_song.items(),
        key=lambda item: hashlib.sha256(
            (UNSEEN_PAIR_VERSION + item[0]).encode()
        ).digest(),
    ):
        candidates.sort(key=lambda pair: hashlib.sha256(pair["id"].encode()).digest())
        count = 0
        for pair in candidates:
            if pair["md5_a"] in used_md5 or pair["md5_b"] in used_md5:
                continue
            row_a, row_b = pair["a"], pair["b"]
            anchors = sorted(
                set(
                    (round(x * SR) / SR, round(y * SR) / SR)
                    for span_a, span_b in zip(
                        row_a["phone_times"], row_b["phone_times"], strict=True
                    )
                    for x, y in zip(span_a, span_b, strict=True)
                )
            )
            units = units_from_phones(
                [
                    [
                        q,
                        round(a[0] * SR),
                        round(a[1] * SR),
                        round(b[0] * SR),
                        round(b[1] * SR),
                    ]
                    for q, a, b in zip(
                        row_a["phones"],
                        row_a["phone_times"],
                        row_b["phone_times"],
                        strict=True,
                    )
                ],
                SR,
            )
            picks = choose_sites(
                read(row_b["audio"]), units, anchors, pair["id"], sites
            )
            if len(picks) < sites:
                continue
            pair["picks"] = picks
            selected.append(pair)
            used_md5.update((pair["md5_a"], pair["md5_b"]))
            count += 1
            if count >= max_pairs_per_song:
                break
    return selected


def run_unseen(args):
    folder = args.out.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    pair_dir = folder / "pairs"
    pair_dir.mkdir(exist_ok=True)
    snapshot = folder / "checkpoint.pt"
    if not snapshot.exists():
        snapshot.write_bytes(args.checkpoint.read_bytes())
    blob = snapshot.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    model = EditModel(args.device, checkpoint_features(state))
    model.restore(state)
    model.eval()
    runtime = Runtime(args.device, model, acceleration="torch")
    candidates = unseen_songs(0, args.sites)
    songs = candidates if not args.songs else candidates[: args.songs]
    train_rows = list(records(BASE / POOL))
    setup = {
        "version": UNSEEN_VERSION,
        "checkpoint_epoch": state.get("epoch"),
        "checkpoint_sha256": digest,
        "source_pairs": len(songs),
        "songs": len(songs),
        "unique_source_recordings": len({row["source_md5"] for row in songs}),
        "evaluated_songs": len(songs),
        "candidate_songs": len(candidates),
        "sites_per_song": args.sites,
        "device": args.device,
        "training_song_overlap": 0,
        "training_recording_overlap": 0,
        "training_clip_overlap": 0,
        "split": "complete unseen training-pool song keys",
    }
    if any(
        row["song_key"] in {r["song_key"] for r in train_rows}
        or row["source_md5"] in {r["source_md5"] for r in train_rows}
        for row in songs
    ):
        raise ValueError("Unseen-song training overlap")
    setup_path = folder / "setup.json"
    if (
        setup_path.exists()
        and json.loads(setup_path.read_text(encoding="utf8")) != setup
    ):
        raise ValueError("Existing unseen-song test configuration differs")
    dump(setup_path, setup)

    for row in tqdm(
        songs,
        desc="Unseen songs",
        unit="song",
        ascii=True,
        dynamic_ncols=True,
        mininterval=2,
    ):
        destination = pair_dir / (row["id"].replace("/", "_") + ".json")
        if destination.exists():
            continue
        waveform = row["wave"]
        teacher = runtime.encode(waveform, False)
        axis_a, axis_b = runtime.align(teacher, runtime.encode(waveform, True))
        cases = [
            {
                "pair": row["id"],
                "song": row["song"],
                "song_key": row["song_key"],
                "kind": "clean",
                **eval_case(axis_a, axis_b, row["anchors"], None),
            }
        ]
        picks = []
        for site, (target, donor) in enumerate(row["picks"]):
            picks.append({"target": asdict(target), "donor": asdict(donor)})
            for kind in ("extra", "missing"):
                edited, edit = edit_wave(waveform, target, donor, kind, SR)
                axis_a, axis_b = runtime.align(teacher, runtime.encode(edited, True))
                metrics = eval_case(axis_a, axis_b, row["anchors"], edit)
                if "reject_and_rejoin" not in metrics:
                    raise ValueError(
                        f"Unscorable unseen song edit {row['id']}/{kind}/{site}"
                    )
                duration = (
                    edit.put / SR if kind == "extra" else (edit.cut1 - edit.cut0) / SR
                )
                duration_bin = (
                    "180-350ms"
                    if duration < 0.35
                    else "350-600ms"
                    if duration < 0.6
                    else "600-900ms"
                )
                cases.append(
                    {
                        "pair": row["id"],
                        "song": row["song"],
                        "song_key": row["song_key"],
                        "kind": kind,
                        "site": site,
                        "corpus": row["corpus"],
                        "duration_s": duration,
                        "duration_bin": duration_bin,
                        **metrics,
                    }
                )
        dump(
            destination,
            {
                "pair": row["id"],
                "song": row["song"],
                "song_key": row["song_key"],
                "corpus": row["corpus"],
                "source_md5": row["source_md5"],
                "picks": picks,
                "cases": cases,
            },
        )
    result = report(folder, setup)
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)


def run_unseen_pairs(args):
    folder = args.out.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    pair_dir = folder / "pairs"
    pair_dir.mkdir(exist_ok=True)
    snapshot = folder / "checkpoint.pt"
    if not snapshot.exists():
        snapshot.write_bytes(args.checkpoint.read_bytes())
    blob = snapshot.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    model = EditModel(args.device, checkpoint_features(state))
    model.restore(state)
    model.eval()
    runtime = Runtime(args.device, model, acceleration="torch")
    pairs = unseen_recording_pairs(args.pairs_per_song, args.sites)
    pool = list(records(BASE / POOL))
    train_ids = {r["source_id"] for r in pool}
    train_md5 = {r["source_md5"] for r in pool}
    train_keys = {r["song_key"] for r in pool}
    if any(
        p["a"]["id"] in train_ids
        or p["b"]["id"] in train_ids
        or p["md5_a"] in train_md5
        or p["md5_b"] in train_md5
        or p["song_key"] in train_keys
        for p in pairs
    ):
        raise ValueError("Unseen paired-take training overlap")
    setup = {
        "version": UNSEEN_PAIR_VERSION,
        "checkpoint_epoch": state.get("epoch"),
        "checkpoint_sha256": digest,
        "source_pairs": len(pairs),
        "songs": len({p["song_key"] for p in pairs}),
        "unique_source_recordings": len(
            {p[k] for p in pairs for k in ("md5_a", "md5_b")}
        ),
        "pairs_per_song_cap": args.pairs_per_song,
        "device": args.device,
        "training_song_overlap": 0,
        "training_recording_overlap": 0,
        "distinct_recording_pairs": True,
        "split": "complete unseen training-pool song keys",
    }
    setup_path = folder / "setup.json"
    if (
        setup_path.exists()
        and json.loads(setup_path.read_text(encoding="utf8")) != setup
    ):
        raise ValueError("Existing paired-take setup differs")
    dump(setup_path, setup)

    for pair in tqdm(
        pairs,
        desc="Unseen recording pairs",
        unit="pair",
        ascii=True,
        dynamic_ncols=True,
        mininterval=2,
    ):
        destination = pair_dir / (pair["id"] + ".json")
        if destination.exists():
            continue
        row_a, row_b = pair["a"], pair["b"]
        audio_a, audio_b = read(row_a["audio"]), read(row_b["audio"])
        times_a, times_b = row_a["phone_times"], row_b["phone_times"]
        anchors = sorted(
            set(
                (round(x * SR) / SR, round(y * SR) / SR)
                for span_a, span_b in zip(times_a, times_b, strict=True)
                for x, y in zip(span_a, span_b, strict=True)
            )
        )
        picks = pair["picks"]
        teacher = runtime.encode(audio_a, False)
        axis_a, axis_b = runtime.align(teacher, runtime.encode(audio_b, True))
        cases = [
            {
                "pair": pair["id"],
                "song": pair["song"],
                "song_key": pair["song_key"],
                "kind": "clean",
                **eval_case(axis_a, axis_b, anchors, None),
            }
        ]
        pick_rows = []
        for site, (target, donor) in enumerate(picks):
            pick_rows.append({"target": asdict(target), "donor": asdict(donor)})
            for kind in ("extra", "missing"):
                edited, edit = edit_wave(audio_b, target, donor, kind, SR)
                axis_a, axis_b = runtime.align(teacher, runtime.encode(edited, True))
                metrics = eval_case(axis_a, axis_b, anchors, edit)
                if "reject_and_rejoin" not in metrics:
                    raise ValueError(
                        f"Unscorable paired edit {pair['id']}/{kind}/{site}"
                    )
                duration = (
                    edit.put / SR if kind == "extra" else (edit.cut1 - edit.cut0) / SR
                )
                duration_bin = (
                    "180-350ms"
                    if duration < 0.35
                    else "350-600ms"
                    if duration < 0.6
                    else "600-900ms"
                )
                cases.append(
                    {
                        "pair": pair["id"],
                        "song": pair["song"],
                        "song_key": pair["song_key"],
                        "kind": kind,
                        "site": site,
                        "duration_s": duration,
                        "duration_bin": duration_bin,
                        **metrics,
                    }
                )
        dump(
            destination,
            {
                "pair": pair["id"],
                "song": pair["song"],
                "song_key": pair["song_key"],
                "corpus_a": pair["corpus_a"],
                "corpus_b": pair["corpus_b"],
                "recording_a": row_a["id"],
                "recording_b": row_b["id"],
                "source_md5_a": pair["md5_a"],
                "source_md5_b": pair["md5_b"],
                "picks": pick_rows,
                "cases": cases,
            },
        )
    if len(list(pair_dir.glob("*.json"))) != len(pairs):
        raise ValueError("Incomplete paired-take benchmark")
    result = report(folder, setup)
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)


def totals(rows):
    n = len(rows)
    if not n:
        return {"cases": 0}
    result = {
        "cases": n,
        "pairs": len({r["pair"] for r in rows}),
        "songs": len({r.get("song_key", r["song"]) for r in rows}),
        "mean_anchor_hit50": float(np.mean([r["hit50"] for r in rows])),
        "mean_anchor_coverage": float(np.mean([r["coverage"] for r in rows])),
    }
    edited = [r for r in rows if r["kind"] != "clean"]
    if edited:
        result.update(
            joint_success=sum(r["reject_and_rejoin"] == 1 for r in edited),
            next_anchor_success=sum(r["next_hit50"] == 1 for r in edited),
        )
        result["joint_rate"] = result["joint_success"] / len(edited)
        result["next_anchor_rate"] = result["next_anchor_success"] / len(edited)

        def rejected(r):
            return r.get(
                "extra_student_rejected", r.get("teacher_unavailable_rejected")
            )

        result["rejection_pass"] = sum(rejected(r) >= 0.8 for r in edited)
        result["mean_rejected_region_fraction"] = float(
            np.mean([rejected(r) for r in edited])
        )
        # Cases from the same pair are correlated; expose pair-mean alongside case-mean.
        groups = {}
        for r in edited:
            groups.setdefault(r["pair"], []).append(r["reject_and_rejoin"])
        result["pair_macro_joint_rate"] = float(
            np.mean([np.mean(v) for v in groups.values()])
        )
    return result


def report(folder, setup):
    complete = [
        json.loads(p.read_text(encoding="utf8"))
        for p in sorted((folder / "pairs").glob("*.json"))
    ]
    rows = [
        {**r, "song_key": r.get("song_key", p.get("song_key", r["song"]))}
        for p in complete
        for r in p["cases"]
    ]
    summary = {
        k: totals([r for r in rows if r["kind"] == k])
        for k in ("clean", "extra", "missing")
    }
    grouped_songs = defaultdict(list)
    for row in rows:
        grouped_songs[row.get("song_key", row["song"])].append(row)
    by_song = {}
    for key, samples in sorted(grouped_songs.items()):
        displays = sorted({r["song"] for r in samples})
        name = displays[0] if len(displays) == 1 else f"{displays[0]} [{key}]"
        by_song[name] = {
            kind: totals([r for r in samples if r["kind"] == kind]) for kind in summary
        }
    macro = {
        k: float(
            np.mean([v[k]["joint_rate"] for v in by_song.values() if v[k]["cases"]])
        )
        for k in ("extra", "missing")
    }
    by_duration = {
        k: {
            b: totals([r for r in rows if r["kind"] == k and r["duration_bin"] == b])
            for b in ("180-350ms", "350-600ms", "600-900ms")
        }
        for k in ("extra", "missing")
    }
    result = {
        "setup": setup,
        "completed_pairs": len(complete),
        "summary": summary,
        "song_macro_joint_rate": macro,
        "by_song": by_song,
        "by_duration": by_duration,
        "edit_sites_per_pair": {p["pair"]: len(p["picks"]) for p in complete},
        "pairs_without_eligible_voiced_edit": [
            p["pair"] for p in complete if not p["picks"]
        ],
        "note": "Multiple edit sites reuse source performances. Synthetic voiced edits on real performances, not naturally occurring word errors or independent speakers. Repeat excluded. No test-based threshold tuning.",
    }
    dump(folder / "summary.json", result)
    version = setup.get("version")
    if version == UNSEEN_VERSION:
        source_description = f"{setup['evaluated_songs']} whole songs absent from AAFA training, {setup['unique_source_recordings']} original recordings across {len({r['corpus'] for r in complete})} corpora. Each comparison starts with the same original performance and inserts/deletes a voiced syllable. The model receives audio only."
    elif version == UNSEEN_PAIR_VERSION:
        source_description = f"{setup['source_pairs']} pairs of distinct TIFA-labelled recordings across {setup['songs']} complete song keys absent from AAFA training. A/B takes have matching phoneme sequences and independent timing/acoustics. Each student take receives an inserted/deleted voiced-syllable challenge. The model receives audio only."
    else:
        source_description = f"{setup['source_pairs']} held-out real singing pairs, {setup['songs']} songs, and {setup['unique_source_recordings']} original recordings. The error edits are inserted/deleted voiced syllables. The model receives audio only."
    lines = [
        "# 扩大多唱／漏唱测试（不含重复唱）",
        "",
        f"冻结检查点：第 {setup['checkpoint_epoch']} 轮，SHA-256 `{setup['checkpoint_sha256']}`。",
        source_description,
        "",
        "| 条件 | 案例数 | 跳对错误且接回 ≤50ms | 接回下一检查点 | 错误区域拒绝达标 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in [("extra", "多唱"), ("missing", "漏唱")]:
        v = summary[key]
        n = v["cases"]
        lines.append(
            f"| {label} | {n} | {v['joint_success']}/{n} ({v['joint_rate']:.1%}) | {v['next_anchor_success']}/{n} | {v['rejection_pass']}/{n} |"
        )
    lines += [
        "",
        f"正常演唱的 50ms 内边界命中率（按录音对平均）：{summary['clean']['mean_anchor_hit50']:.1%}。",
        f"按曲目等权的完整成功率：多唱 {macro['extra']:.1%}，漏唱 {macro['missing']:.1%}。",
        f"按录音对等权的完整成功率：多唱 {summary['extra']['pair_macro_joint_rate']:.1%}，漏唱 {summary['missing']['pair_macro_joint_rate']:.1%}。",
        "",
        "| 曲目 | 多唱成功/案例 | 漏唱成功/案例 |",
        "|---|---:|---:|",
    ]
    for song, v in by_song.items():
        lines.append(
            f"| {song} | {v['extra'].get('joint_success', 0)}/{v['extra']['cases']} | {v['missing'].get('joint_success', 0)}/{v['missing']['cases']} |"
        )
    lines += [
        "",
        "完整成功要求错误内部至少 80% 被拒绝且其后 1 秒内第一个参考检查点偏差不超过 50ms；无法给出映射算失败。不会因某案例没有后续检查点而悄悄移出分母，选址时已检查能否评分。",
        "",
        (
            "A/B 是整首歌都未进入训练池的两条独立演唱。每个配对使用互不重复的原始录音，两边的音素序列由 TIFA 核验一致；错误是后来在学生录音中插入或删除的有声音节。测试仍是合成错唱，不等同于自然发生的歌词错误。"
            if setup.get("version") == UNSEEN_PAIR_VERSION
            else "这些案例来自同一条真实录音，错误位置在程序中合成。多个站点共享音频，不代表同等数量的独立演唱。"
        ),
    ]
    lines += ["", "| 错误时长 | 多唱成功/案例 | 漏唱成功/案例 |", "|---|---:|---:|"]
    for bin_ in ("180-350ms", "350-600ms", "600-900ms"):
        a, b = by_duration["extra"][bin_], by_duration["missing"][bin_]
        lines.append(
            f"| {bin_} | {a.get('joint_success', 0)}/{a['cases']} | {b.get('joint_success', 0)}/{b['cases']} |"
        )
    (folder / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return result


def run(args):
    folder = args.out.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    snapshot = folder / "checkpoint.pt"
    if not snapshot.exists():
        blob = args.checkpoint.read_bytes()
        snapshot.write_bytes(blob)
    else:
        blob = snapshot.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    model = EditModel(args.device, checkpoint_features(state))
    model.restore(state)
    model.eval()
    rt = Runtime(args.device, model, acceleration="torch")
    pairs = list(held_pairs())
    setup = {
        "version": VERSION,
        "checkpoint_epoch": state.get("epoch"),
        "checkpoint_sha256": sha,
        "source_pairs": len(pairs),
        "songs": len({p["song"] for p in pairs}),
        "unique_source_recordings": len(
            {p[k]["source_md5"] for p in pairs for k in ("a", "b")}
        ),
        "max_sites_per_pair": args.sites,
        "source_split": "test",
        "device": args.device,
        "training_overlap_by_recording_or_id": 0,
    }
    if (folder / "setup.json").exists() and json.loads(
        (folder / "setup.json").read_text(encoding="utf8")
    ) != setup:
        raise ValueError("Existing result configuration differs")
    dump(folder / "setup.json", setup)
    (folder / "pairs").mkdir(exist_ok=True)
    for p in tqdm(
        pairs,
        desc="Expanded test",
        ascii=True,
        dynamic_ncols=True,
        unit="pair",
        mininterval=3,
    ):
        dest = folder / "pairs" / (p["id"] + ".json")
        if dest.exists():
            continue
        a, b = [read(p[k]["path"], p[k]["crop"]) for k in ("a", "b")]
        sites = choose_sites(b, p["units"], p["anchors"], p["id"], args.sites)
        teacher = rt.encode(a, False)
        ax, bx = rt.align(teacher, rt.encode(b, True))
        cases = [
            {
                "pair": p["id"],
                "song": p["song"],
                "kind": "clean",
                **eval_case(ax, bx, p["anchors"], None),
            }
        ]
        picks = []
        for j, (target, donor) in enumerate(sites):
            picks.append({"target": asdict(target), "donor": asdict(donor)})
            for kind in ("extra", "missing"):
                w, edit = edit_wave(b, target, donor, kind, SR)
                ax, bx = rt.align(teacher, rt.encode(w, True))
                metrics = eval_case(ax, bx, p["anchors"], edit)
                if "reject_and_rejoin" not in metrics:
                    raise ValueError(f"Unscorable case: {p['id']}/{kind}/{j}")
                duration = (
                    edit.put / SR if kind == "extra" else (edit.cut1 - edit.cut0) / SR
                )
                cases.append(
                    {
                        "pair": p["id"],
                        "song": p["song"],
                        "kind": kind,
                        "site": j,
                        "duration_s": duration,
                        "duration_bin": "180-350ms"
                        if duration < 0.35
                        else "350-600ms"
                        if duration < 0.6
                        else "600-900ms",
                        **metrics,
                    }
                )
        dump(dest, {"pair": p["id"], "picks": picks, "cases": cases})
    result = report(folder, setup)
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    q = sub.add_parser("test-set")
    q.add_argument(
        "--checkpoint", type=Path, default=OUT / "aafa_dual_cvec" / "best.pt"
    )
    q.add_argument("--out", type=Path, default=OUT / "expanded_extra_missing")
    q.add_argument("--sites", type=int, default=3)
    q.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    q.add_argument("--per-song", type=int, default=3)
    q = sub.add_parser("unseen-songs")
    q.add_argument(
        "--checkpoint", type=Path, default=OUT / "aafa_dual_cvec" / "best.pt"
    )
    q.add_argument("--out", type=Path, default=OUT / "unseen_song_extra_missing")
    q.add_argument("--sites", type=int, default=2)
    q.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    q.add_argument(
        "--songs",
        type=int,
        default=0,
        help="maximum eligible unseen songs, zero evaluates all",
    )
    q = sub.add_parser("unseen-paired")
    q.add_argument(
        "--checkpoint", type=Path, default=OUT / "aafa_dual_cvec" / "best.pt"
    )
    q.add_argument("--out", type=Path, default=OUT / "unseen_paired_extra_missing_v2")
    q.add_argument("--sites", type=int, default=2)
    q.add_argument("--pairs-per-song", type=int, default=2)
    q.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    if a.sites < 1:
        raise ValueError("sites must be positive")
    torch.set_num_threads(1 if a.device == "cpu" else 2)
    if a.mode == "unseen-songs":
        run_unseen(a)
    elif a.mode == "unseen-paired":
        run_unseen_pairs(a)
    else:
        run(a)
