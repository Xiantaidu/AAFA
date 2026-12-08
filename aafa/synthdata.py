"""Build a relocatable, train-only synthetic AAFA corpus from the original dry slices."""

from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import unicodedata
import numpy as np
import soundfile as sf
from .dataset import OUT, ROM, ROOT, records, dump

SR = 44100
BASE = ROOT / "dataset" / "synthetic_v1"
HIFI = Path(os.environ.get("AAFA_HIFISAMPLER_ROOT", ROOT / ".tools" / "hifisampler"))
MODEL = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"
MODEL_SHA = "d6dd28909d2a1a2dcf74b3e3aa0b82b48695b87979fdf41561940aeecd85c67f"
VERSION = "aafa-synth-v1.0"
SEED = 2711


def hashfile(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def song_key(s):
    s = (
        unicodedata.normalize("NFKC", s)
        .casefold()
        .translate(str.maketrans({"爱": "愛", "风": "風", "银": "銀", "龙": "龍"}))
    )
    return "".join(c for c in s if c.isalnum())


def sources():
    pairs = list(records(OUT / "pairs.jsonl"))
    blocked_songs = {song_key(p["song"]) for p in pairs if p["split"] != "train"}
    held_md = {
        p[k]["source_md5"] for p in pairs if p["split"] != "train" for k in ("a", "b")
    }
    held_ids = {p[k]["id"] for p in pairs if p["split"] != "train" for k in ("a", "b")}
    selected = {}
    excluded = set()
    for p in pairs:
        if p["split"] != "train":
            continue
        for side in ("a", "b"):
            ref = p[side]
            id_ = ref["id"]
            if (
                song_key(p["song"]) in blocked_songs
                or ref["source_md5"] in held_md
                or id_ in held_ids
            ):
                excluded.add(id_)
                continue
            selected[id_] = (p["song"], ref)
    items = []
    for f in ("train.jsonl", "dev.jsonl"):
        for t in records(ROM / "pipeline_artifacts" / "dual_ctc" / f):
            if t["id"] not in selected:
                continue
            song, r = selected[t["id"]]
            assert (
                Path(r["path"]) == Path(t["audio"])
                and (ROM / "dataset" / "tifa_output") in Path(t["textgrid"]).parents
            )
            items.append((song, r, t))
    if len(items) != len(selected):
        raise ValueError("Missing/duplicate TIFA record")
    return sorted(
        items, key=lambda item: hashlib.sha256(item[1]["id"].encode()).digest()
    ), len(excluded)


def make_map(n, phones, rng):
    # Start/end of sufficiently long vowels and unlabelled pauses are natural tempo controls.
    vowels = {"a", "i", "u", "e", "o"}
    marked = {0, n}
    candidates = []
    for i, (phone, start, end) in enumerate(phones):
        if phone.lower() in vowels and end - start >= int(0.115 * SR):
            candidates.append((start, end, "vowel"))
        if i and start - phones[i - 1][2] >= int(0.15 * SR):
            candidates.append((phones[i - 1][2], start, "pause"))
    rng.shuffle(candidates)
    chosen = sorted(candidates[: min(len(candidates), max(2, round(n / SR / 1.6)))])
    for a, b, _ in chosen:
        marked.update((a, b))
    # Long untouched regions still get local tempo movement, not just uniform speed.
    for a, b in zip(sorted(marked), sorted(marked)[1:]):
        if b - a > int(1.1 * SR):
            marked.update(
                np.rint(
                    np.linspace(a, b, 1 + int(np.ceil((b - a) / (0.9 * SR))))
                ).astype(int)
            )
    if len(marked) < 3:
        marked.add(n // 2)
    x = np.array(sorted(marked), dtype=np.int64)
    ratios = rng.uniform(0.86, 1.18, len(x) - 1)
    accent = {(a, b): k for a, b, k in chosen}
    for i, (a, b) in enumerate(zip(x, x[1:])):
        if (a, b) in accent:
            ratios[i] = rng.choice([rng.uniform(0.67, 0.85), rng.uniform(1.24, 1.55)])
    # Guarantee both a shorter and a longer region, even for very short clips.
    longest = np.argsort(np.diff(x))[-2:]
    ratios[longest[0]] = min(ratios[longest[0]], 0.83)
    ratios[longest[1]] = max(ratios[longest[1]], 1.22)
    y = np.r_[
        0, np.cumsum(np.maximum(1, np.rint(np.diff(x) * ratios).astype(np.int64)))
    ]
    return x, y


def wsola(w, x, y):
    # Anchor each overlap search to the absolute inverse map: local phase adjustment cannot accumulate.
    h = 640
    radius = 288
    pad = 2 * h + radius
    src = np.pad(w, (pad, pad), mode="edge")
    n = int(y[-1])
    out = np.zeros(n + 2 * h, np.float32)
    out[: 2 * h] = src[pad : pad + 2 * h]
    fade = (0.5 - 0.5 * np.cos(np.pi * (np.arange(h) + 0.5) / h)).astype("float32")
    pos = np.arange(h, n, h)
    centers = np.interp(np.minimum(pos + h, y[-1]), y, x) + (pos + h - y[-1]).clip(
        min=0
    )
    for j, center in zip(pos, centers):
        at = int(np.clip(round(center) - h, -h, len(w) - h))
        start = pad + at - radius
        window = src[start : start + 2 * radius + h]
        old = out[j : j + h].copy()
        e = float(old @ old)
        shift = radius
        if e > 1e-7:
            sums = np.r_[0.0, np.cumsum(window * window, dtype="float64")]
            ener = sums[h:] - sums[:-h]
            score = np.correlate(window, old, "valid") / np.sqrt(
                np.maximum(ener * e, 1e-16)
            )
            score -= 0.035 * np.abs(np.arange(len(score)) - radius) / radius
            shift = int(np.argmax(score))
        grain = src[start + shift : start + shift + 2 * h]
        out[j : j + h] = old * (1 - fade) + grain[:h] * fade
        out[j + h : j + 2 * h] = grain[h:]
    return out[:n]


def pitch_track(w):
    import parselmouth

    pitch = parselmouth.Sound(w, sampling_frequency=SR).to_pitch_ac(
        time_step=0.005,
        pitch_floor=65,
        pitch_ceiling=1200,
        very_accurate=False,
        voicing_threshold=0.50,
    )
    return pitch.xs() * SR, pitch.selected_array["frequency"]


def sample_pitch(at, pt, f):
    idx = np.searchsorted(pt, at).clip(1, len(pt) - 1)
    idx -= ((at - pt[idx - 1]) < (pt[idx] - at)).astype(int)
    valid = f > 0
    if not np.any(valid):
        return np.zeros(len(at), "float32")
    logf = np.interp(at, pt[valid], np.log(f[valid]))
    return np.where(valid[idx], np.exp(logf), 0.0).astype("float32")


class HifiRenderer:
    def __init__(self, root):
        import torch

        sys.dont_write_bytecode = True
        sys.path.insert(0, str(Path(root).resolve()))
        from util.nsf_hifigan import Generator
        from util.utils import AttrDict
        from util.wav2mel import PitchAdjustableMelSpectrogram

        p = Path(root) / MODEL / "model.ckpt"
        if hashfile(p) != MODEL_SHA:
            raise ValueError("Unexpected vocoder checkpoint")
        c = json.loads(p.with_name("config.json").read_text(encoding="utf8"))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        net = Generator(AttrDict(c))
        net.load_state_dict(
            torch.load(p, weights_only=True, map_location="cpu")["generator"],
            strict=True,
        )
        net.eval()
        net.remove_weight_norm()
        self.net = net.requires_grad_(False).to(self.device)
        self.mel = PitchAdjustableMelSpectrogram(
            sample_rate=SR,
            n_fft=c["n_fft"],
            win_length=c["win_size"],
            hop_length=128,
            f_min=c["fmin"],
            f_max=c["fmax"],
            n_mels=c["num_mels"],
        )
        self.hop = c["hop_size"]

    def render(self, w, x, y, st, track):
        import torch

        with torch.inference_mode():
            # Half-hop centred STFT convention of the bundled HiFiSampler analyser.
            # Reflect pad for the last incomplete 128-sample analysis frame.
            wav = torch.from_numpy(np.pad(w, (0, (-len(w)) % 128), mode="reflect"))[
                None
            ].to(self.device)
            m = self.mel(wav).clamp_min(1e-9).log()
            h = self.hop
            nf = (int(y[-1]) + h - 1) // h
            bpos = (np.arange(nf) + 0.5) * h
            apos = np.interp(bpos, y, x)
            coord = np.clip(apos / 128 - 0.5, 0, m.shape[-1] - 1)
            i = np.floor(coord).astype(int)
            wgt = torch.as_tensor(coord - i, device=self.device, dtype=torch.float32)
            i = torch.as_tensor(i, device=self.device)
            mel = (
                m[..., i] * (1 - wgt) + m[..., (i + 1).clamp_max(m.shape[-1] - 1)] * wgt
            )
            f = sample_pitch(apos, *track) * 2 ** (st / 12)
            f0 = torch.from_numpy(f)[None].to(self.device)
            out = self.net(mel, f0).flatten()[: int(y[-1])].cpu().numpy().copy()
        if len(out) != y[-1]:
            raise ValueError("Vocoder length mismatch")

        def rms(v):
            return np.sqrt(np.mean(np.square(v, dtype=np.float64)))

        gain = np.clip(rms(w) / max(rms(out), 1e-8), 0.5, 2.0)
        out *= min(gain, 0.98 / max(np.max(np.abs(out)), 0.001))
        return out


def valid_wave(w):
    return (
        w.ndim == 1
        and np.isfinite(w).all()
        and np.mean(w * w) > 1e-9
        and np.max(np.abs(w)) <= 1.001
    )


def materialize(item, dest, hifi):
    song, ref, t = item
    source = Path(ref["path"])
    sid = hashlib.sha256(ref["id"].encode()).hexdigest()[:16]
    folder = dest / "clips" / sid
    folder.mkdir(parents=True, exist_ok=True)
    a = folder / "A.flac"
    source_sha = hashfile(source)
    if a.exists() and hashfile(a) != source_sha:
        raise ValueError(f"Conflicting source at {a}")
    if not a.exists():
        tmp = a.with_suffix(".part")
        shutil.copyfile(source, tmp)
        tmp.replace(a)
    w, sr = sf.read(a, dtype="float32")
    assert sr == SR and valid_wave(w)
    n = len(w)
    phones = [
        (p, int(np.clip(round(s * SR), 0, n)), int(np.clip(round(e * SR), 0, n)))
        for p, (s, e) in zip(t["phones"], t["phone_times"], strict=True)
    ]
    phones = [k for k in phones if k[2] > k[1]]
    if not phones:
        raise ValueError("Empty source labels")
    track = None
    result = []
    for kind in ("rhythm", "hifigan"):
        b = folder / f"B_{kind}.flac"
        label = folder / f"{kind}.json"
        seed = int.from_bytes(
            hashlib.sha256(f"{VERSION}:{SEED}:{sid}:{kind}".encode()).digest()[:8],
            "little",
        )
        rng = np.random.default_rng(seed)
        x, y = make_map(n, phones, rng)
        st = int(rng.choice([-5, -4, -3, -2, 2, 3, 4, 5])) if kind == "hifigan" else 0
        row = {
            "id": sid + "_" + kind,
            "source_id": ref["id"],
            "song": song,
            "split": "train",
            "method": kind,
            "semitones": st,
            "a": a.relative_to(dest).as_posix(),
            "b": b.relative_to(dest).as_posix(),
            "label": label.relative_to(dest).as_posix(),
            "duration_a_s": n / SR,
            "duration_b_s": int(y[-1]) / SR,
        }
        if label.exists() and b.exists():
            meta = json.loads(label.read_text(encoding="utf8"))
            if (
                meta["version"] == VERSION
                and meta["source_sha256"] == source_sha
                and meta["seed"] == seed
                and meta["b_sha256"] == hashfile(b)
                and meta["knots_samples"] == np.stack([x, y], 1).tolist()
            ):
                result.append(row)
                continue
            raise ValueError(f"Existing pair does not match current configuration: {b}")
        if kind == "hifigan":
            track = pitch_track(w) if track is None else track
            v = hifi.render(w, x, y, st, track)
        else:
            v = wsola(w, x, y)
        if len(v) != y[-1] or not valid_wave(v):
            raise ValueError(f"Bad render: {sid} {kind}")
        tmp = b.with_suffix(".part")
        sf.write(tmp, v, SR, format="FLAC", subtype="PCM_16")
        tmp.replace(b)
        grid = np.arange(0, n, 441, dtype="int64")
        bgrid = np.interp(grid, x, y)
        pout = [
            {
                "phone": p,
                "a": [round(s / SR, 7), round(e / SR, 7)],
                "b": [round(float(z) / SR, 7) for z in np.interp([s, e], x, y)],
            }
            for p, s, e in phones
        ]
        dump(
            label,
            {
                **row,
                "version": VERSION,
                "seed": seed,
                "teacher": "TIFA (A); B is propagated by the programmed warp",
                "source_md5": ref["source_md5"],
                "source_sha256": source_sha,
                "b_sha256": hashfile(b),
                "direction": "A_to_B",
                "sample_rate": SR,
                "knots_samples": np.stack([x, y], 1).tolist(),
                "mapping_10ms_s": [
                    [round(int(a0) / SR, 3), round(float(b0) / SR, 7)]
                    for a0, b0 in zip(grid, bgrid)
                ],
                "phones_s": pout,
            },
        )
        result.append(row)
    return result


def build(dest=BASE, hifi_root=HIFI, limit=None):
    import torch

    torch.set_num_threads(2)
    items, excluded = sources()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = items if limit is None else items[:limit]
    rows = []
    h = HifiRenderer(hifi_root)
    print(
        "train sources",
        len(target),
        "heldout alias exclusions",
        excluded,
        "device",
        h.device,
        flush=True,
    )
    for i, it in enumerate(target):
        rows.extend(materialize(it, dest, h))
        if (i + 1) % 50 == 0 or i == 0:
            print(i + 1, "/", len(target), "sources", flush=True)
    name = "train.jsonl" if limit is None else f"pilot-{limit}.jsonl"
    mf = dest / name
    tmp = mf.with_suffix(".tmp")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )
    tmp.replace(mf)
    summary = {
        "version": VERSION,
        "sources": len(target),
        "pairs": len(rows),
        "songs": len({r["song"] for r in rows}),
        "by_method": dict(Counter(r["method"] for r in rows)),
        "shift_histogram": dict(
            Counter(r["semitones"] for r in rows if r["method"] == "hifigan")
        ),
        "original_hours_unique": sum(
            r["duration_a_s"] for r in rows if r["method"] == "rhythm"
        )
        / 3600,
        "generated_hours": sum(r["duration_b_s"] for r in rows) / 3600,
        "excluded_train_clips_with_heldout_alias_or_recording": excluded,
        "vocoder": MODEL,
        "vocoder_sha256": MODEL_SHA,
    }
    dump(
        dest / ("summary.json" if limit is None else f"pilot-{limit}-summary.json"),
        summary,
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--hifi-root", type=Path, default=HIFI)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    build(a.out, a.hifi_root, a.limit)
