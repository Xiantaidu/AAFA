"""Reproducible paired timing challenges, with identity and abstention metrics."""

from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from .dataset import dump
from .features import SR, read
from .phone_types import is_boundary_phone

VERSION = "paired-timing-challenge-v1"


def stable_rank(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def select_by_song(rows, limit):
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda row: stable_rank(row["id"])):
        groups[row["song_key"]].append(row)
    result = []
    while len(result) < min(limit, len(rows)):
        for song in sorted(groups, key=stable_rank):
            if groups[song] and len(result) < limit:
                result.append(groups[song].pop(0))
    return result


def assert_disjoint(train_rows, evaluation_rows, resolve_path):
    """Guard source songs, paths and available recording digests before slicing."""
    train_songs = {row["song_key"] for row in train_rows}
    if train_songs & {row["song_key"] for row in evaluation_rows}:
        raise ValueError("Challenge shares training songs")
    train_paths = {Path(resolve_path(row[side + "_feature_path"])).resolve()
                   for row in train_rows for side in ("a", "b")}
    valid_paths = {Path(resolve_path(row[side + "_feature_path"])).resolve()
                   for row in evaluation_rows for side in ("a", "b")}
    if train_paths & valid_paths:
        raise ValueError("Challenge shares training audio paths")
    keys = [f"{side}_{suffix}" for side in ("a", "b")
            for suffix in ("sha256", "source_sha256", "source_md5")]
    train_hashes = {str(row[key]) for row in train_rows for key in keys if row.get(key)}
    valid_hashes = {str(row[key]) for row in evaluation_rows for key in keys if row.get(key)}
    if train_hashes & valid_hashes:
        raise ValueError("Challenge shares training recording hashes")


def timing_knots(samples, identity):
    """Nonlinear resampling with known sample coordinates; pitch changes too."""
    phase = int(stable_rank(identity)[:8], 16) % 2
    source = np.array([0, samples // 3, 2 * samples // 3, samples], dtype=np.float64)
    factors = np.array([1.23, .79, 1.12] if phase else [.81, 1.26, .92])
    target = np.r_[0., np.cumsum(np.rint(np.diff(source) * factors))]
    return source, target


def make_case(row, variant, cohort, output, resolve_path, *, language="zh", distractor=None):
    """Transform audio and annotations together, before extracting any features."""
    sample_rate = float(row.get("sample_rate", SR))
    if sample_rate != SR:
        raise ValueError("Challenge manifests must use the 48 kHz sample clock")
    a_path = Path(resolve_path(row["a_feature_path"])).resolve()
    b_path = Path(resolve_path(row["b_feature_path"])).resolve()
    phones = [list(phone) for phone in row["phones_samples"] if is_boundary_phone(phone[0])]
    if not phones:
        raise ValueError("No known phone intervals in challenge")
    case = {
        "id": f"{cohort}:{row['id']}:{variant}", "song_key": row["song_key"],
        "cohort": cohort, "variant": variant, "language": language,
        "a_path": str(a_path), "b_path": str(b_path),
        "a_duration": float(row["a_duration_s"]), "b_duration": float(row["b_duration_s"]),
        "phones_a": [[p, a0 / SR, a1 / SR] for p, a0, a1, _, _ in phones],
        "phones_b": [[p, b0 / SR, b1 / SR] for p, _, _, b0, b1 in phones],
        "matches": [[a0 / SR, a1 / SR, b0 / SR, b1 / SR] for _, a0, a1, b0, b1 in phones],
        "reject_a": [], "reject_b": [], "transform": {"kind": variant},
    }
    if variant == "clean":
        return case
    wave = read(b_path)
    samples = len(wave)
    if variant == "warp":
        source, target = timing_knots(samples, case["id"])
        positions = np.interp(np.arange(int(target[-1])), target, source)
        altered = np.interp(positions, np.arange(samples), wave).astype(np.float32)
        def transform(seconds):
            return float(np.interp(seconds * SR, source, target) / SR)
        case["transform"].update(source_samples=source.tolist(), target_samples=target.tolist(),
                                 pitch_preserved=False)
    elif variant == "shift":
        prefix = round(.37 * SR)
        altered = np.pad(wave, (prefix, 0))
        def transform(seconds):
            return seconds + prefix / SR
        case["reject_b"] = [[0., prefix / SR]]
        case["transform"]["prefix_samples"] = prefix
    elif variant in ("delete", "insert"):
        candidates = [(i, phone) for i, phone in enumerate(phones)
                      if phone[3] >= .3 * SR and phone[4] < samples - .3 * SR
                      and phone[4] - phone[3] >= .08 * SR]
        if not candidates:
            return None
        index, (_, a0, a1, left, right) = min(
            candidates, key=lambda pair: abs((pair[1][3] + pair[1][4]) / 2 - samples / 2),
        )
        left, right = int(left), int(right)
        if variant == "delete":
            altered = np.r_[wave[:left], wave[right:]]
            delta = (right - left) / SR
            def transform(seconds):
                return seconds if seconds <= left / SR else max(left / SR, seconds - delta)
            case["reject_a"] = [[a0 / SR, a1 / SR]]
            del case["matches"][index]
            del case["phones_b"][index]
            case["transform"].update(cut_samples=[left, right])
        else:
            if distractor is None:
                raise ValueError("Insertion needs held-out distractor audio")
            extra = read(distractor)
            extra = extra[:min(len(extra), round(.6 * SR))]
            if not len(extra):
                raise ValueError("Empty insertion audio")
            altered = np.r_[wave[:left], extra, wave[left:]]
            delta = len(extra) / SR
            # Start and end need different ownership at the insertion boundary.
            def transform(seconds):
                return seconds if seconds < left / SR else seconds + delta
            case["reject_b"] = [[left / SR, left / SR + delta]]
            case["transform"].update(at_sample=left, inserted_samples=len(extra),
                                     distractor=str(Path(distractor).resolve()))
    else:
        raise ValueError(f"Unknown timing challenge: {variant}")
    for phone in case["phones_b"]:
        start, end = phone[1:]
        phone[1] = transform(start)
        phone[2] = (end if variant == "insert" and end <= left / SR else transform(end))
    for match in case["matches"]:
        start, end = match[2:]
        match[2] = transform(start)
        match[3] = (end if variant == "insert" and end <= left / SR else transform(end))
    if len(altered) / SR > 40:
        raise ValueError("Timing challenge exceeds 40-second feature limit")
    path = Path(output) / "audio" / (stable_rank(case["id"])[:24] + ".wav")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, altered, SR, subtype="FLOAT")
    case["b_path"] = str(path.resolve())
    case["b_duration"] = len(altered) / SR
    return case


def anchors(case):
    """True corresponding phone boundaries, not interpolated vowel interiors."""
    return np.asarray(sorted({(m[0], m[2]) for m in case["matches"]}
                             | {(m[1], m[3]) for m in case["matches"]}), dtype=float).reshape(-1, 2)


def rejection_points(case, side):
    points = []
    for start, end in case["reject_" + side]:
        # Exclude splice/feature context from rejection scoring.
        points.extend(np.arange(start + .04, end - .04, .02).tolist())
    return np.asarray(points)


def error_summary(errors):
    values = np.asarray(errors, dtype=float)
    valid = np.isfinite(values)
    if not len(values):
        return {"anchors": 0, "coverage": None, "median_ms": None, "p90_ms": None,
                "hit20": None, "hit30": None, "hit50": None}
    return {"anchors": len(values), "coverage": float(valid.mean()),
            "median_ms": float(np.median(values[valid])) if valid.any() else None,
            "p90_ms": float(np.percentile(values[valid], 90)) if valid.any() else None,
            **{f"hit{tolerance}": float(np.mean(valid & (values <= tolerance + 1e-7)))
               for tolerance in (20, 30, 50)}}


def save_manifest(output, cases, provenance):
    dump(Path(output) / "manifest.json", {"version": VERSION, "provenance": provenance, "cases": cases})
