"""Train an audio-only syllable correspondence head on reference intervals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from .augmentation import student_augment
from .dataset import records
from .features import SR, read
from .phone_types import phone_type
from .real_pair_finetune import assert_pair_splits_disjoint
from .inference_cli import runtime
from .voiced_edits import Unit, edit_wave
from .window_training import warp_student_timeline

FORMAT = "aafa-syllable-match-v1"
TRAINING_PROTOCOL = "balanced-roles-v2"
POOL_BINS = 3
WINDOW_SYLLABLES = 8
SELECTION_METRICS = ("matched", "long_mismatched_duration", "omission_rejected", "after_omission")


@dataclass(frozen=True)
class Syllable:
    name: str
    teacher: tuple[int, int]
    student: tuple[int, int]
    teacher_rime_start: int
    student_rime_start: int


class SyllableMatcher(nn.Module):
    """Score interval pairs and an explicit unmatched candidate in each direction."""

    def __init__(self, embedding_dim):
        super().__init__()
        features = POOL_BINS * embedding_dim
        self.match = nn.Sequential(nn.Linear(2 * features, 128), nn.SiLU(), nn.Linear(128, 1))
        self.unmatched = nn.Sequential(nn.Linear(features, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, teacher, student):
        a, b = teacher.flatten(1), student.flatten(1)
        pair_features = torch.cat(((a[:, None] - b).abs(), a[:, None] * b), dim=-1)
        logits = self.match(pair_features).squeeze(-1)
        return (torch.cat((logits, self.unmatched(a)), dim=1),
                torch.cat((logits.T, self.unmatched(b)), dim=1))


def paired_syllables(phones):
    syllables = []
    previous = None
    for phone, a0, a1, b0, b1 in phones:
        category = phone_type(phone, "zh")
        if category == 0:
            a_start, b_start = a0, b0
            name = phone
            if previous is not None:
                symbol, pa0, pa1, pb0, pb1 = previous
                if 0 <= a0 - pa1 <= .04 * SR and 0 <= b0 - pb1 <= .04 * SR:
                    a_start, b_start = pa0, pb0
                    name = f"{symbol}_{phone}"
            if min(a1 - a_start, b1 - b_start) >= .075 * SR:
                syllables.append(Syllable(name, (a_start, a1), (b_start, b1), a0, b0))
        previous = (phone, a0, a1, b0, b1) if category == 1 else None
    return syllables


def choose_window(row, rng, *, validation=False):
    syllables = paired_syllables(row["phones_samples"])
    if len(syllables) < 4:
        return None
    size = min(WINDOW_SYLLABLES, len(syllables))
    windows = [syllables[i:i + size] for i in range(len(syllables) - size + 1)]
    windows = [window for window in windows
               if max(window[-1].teacher[1] - window[0].teacher[0],
                      window[-1].student[1] - window[0].student[0]) <= 16 * SR]
    if not windows:
        return None
    if validation:
        return max(windows, key=lambda window: max(
            max(s.teacher[1] - s.teacher_rime_start, s.student[1] - s.student_rime_start)
            for s in window[1:-1]))
    return windows[int(rng.integers(len(windows)))]


def episode(row, syllables, rng, *, omit, augment):
    a0 = max(0, syllables[0].teacher[0] - round(.15 * SR))
    b0 = max(0, syllables[0].student[0] - round(.15 * SR))
    a = read(row["a_path"], (a0 / SR, syllables[-1].teacher[1] / SR + .15))
    b = read(row["b_path"], (b0 / SR, syllables[-1].student[1] / SR + .15))
    teacher = [(lo - a0, hi - a0) for lo, hi in (s.teacher for s in syllables)]
    student = [(lo - b0, hi - b0) for lo, hi in (s.student for s in syllables)]

    if augment:
        segments = [["syllable", *sa, *sb, i]
                    for i, (sa, sb) in enumerate(zip(teacher, student, strict=True))]
        rimes = [["vowel", s.teacher_rime_start - a0, sa[1], s.student_rime_start - b0, sb[1]]
                 for s, sa, sb in zip(syllables, teacher, student, strict=True)]
        b, _ = student_augment(b, SR, rimes, rng)
        b, warped, _ = warp_student_timeline(b, (), rimes, segments, rng, SR)
        student = [(p, q) for _, _, _, p, q, _ in warped]

    student_ids = list(range(len(syllables)))
    omitted = None
    if omit:
        choices = [i for i in range(1, len(syllables) - 1)
                   if syllables[i].name not in (syllables[i - 1].name, syllables[i + 1].name)]
        if choices:
            if augment and rng.random() < .5:
                omitted = int(rng.choice(choices))
            else:
                omitted = max(choices, key=lambda i: teacher[i][1] - teacher[i][0])
            start, end = student[omitted]
            unit = Unit(syllables[omitted].name, *teacher[omitted], start, end)
            b, _ = edit_wave(b, unit, None, "missing", SR)
            removed = end - start
            student = student[:omitted] + [(lo - removed, hi - removed)
                                            for lo, hi in student[omitted + 1:]]
            student_ids.pop(omitted)
    return (a, b), (teacher, student), student_ids, omitted


def pool(frames, times, spans):
    pooled = []
    for lo, hi in spans:
        lo, hi = np.searchsorted(times, (lo / SR, hi / SR))
        if lo == hi:
            raise ValueError("A retained syllable has no AAFA feature frames")
        segment = frames[lo:hi].T.unsqueeze(0)
        bins = F.adaptive_avg_pool1d(segment, POOL_BINS).squeeze(0).T
        pooled.append(F.normalize(bins, dim=-1))
    return torch.stack(pooled)


@torch.no_grad()
def features(rt, waves, spans):
    a, b = [rt.encode(wave, student=i == 1).cvec for i, wave in enumerate(waves)]
    x, y = rt.model.base.frame_embeddings(a, b)
    return pool(x, a.t, spans[0]), pool(y, b.t, spans[1])


def targets(teacher_count, student_ids, device):
    ta = torch.full((teacher_count,), len(student_ids), dtype=torch.long, device=device)
    tb = torch.tensor(student_ids, dtype=torch.long, device=device)
    ta[tb] = torch.arange(len(student_ids), device=device)
    return ta, tb


def episode_loss(model, pair, indexes, *, swapped_roles=False, omitted=None, rejoin_weight=0.0):
    labels = targets(len(pair[int(swapped_roles)]), indexes, pair[0].device)
    if swapped_roles:
        labels = labels[::-1]
    outputs = model(*pair)
    losses = []
    for logits, target in zip(outputs, labels, strict=True):
        weight = 1 + (target == logits.shape[-1] - 1).float()
        losses.append((F.cross_entropy(logits, target, reduction="none") * weight).sum() / weight.sum())
    loss = torch.stack(losses).mean()
    if omitted is not None and rejoin_weight:
        full, shortened = outputs[::-1] if swapped_roles else outputs
        next_full = omitted + 1
        next_shortened = indexes.index(next_full)
        margins = torch.stack((
            full[next_full, -1] - full[next_full, next_shortened],
            shortened[next_shortened, -1] - shortened[next_shortened, next_full],
        ))
        loss = loss + rejoin_weight * F.softplus(margins).mean()
    return loss


def validation_pairs(rows, per_song, rt, seed):
    songs = defaultdict(list)
    for row in rows:
        if row["a_path"] < row["b_path"]:
            songs[row["song_key"]].append(row)
    for _, group in sorted(songs.items()):
        group.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['pair_id']}".encode()).digest())
        used = 0
        for row in group:
            syllables = choose_window(row, None, validation=True)
            if syllables is None:
                continue
            for omit in (False, True):
                waves, spans, indices, omitted = episode(row, syllables, None, omit=omit, augment=False)
                if omit and omitted is None:
                    break
                for swapped in (False, True):
                    pair = features(rt, waves[::-1], spans[::-1]) if swapped else features(rt, waves, spans)
                    yield pair, spans, indices, omitted, swapped
            used += 1
            if used == per_song:
                break


@torch.no_grad()
def evaluate(model, validation):
    hits = Counter()
    counts = Counter()
    for pair, spans, indices, omitted, swapped_roles in validation:
        logits = model(*pair)
        # Evaluate in original interval order, regardless of which encoder saw each track.
        a, b = logits[::-1] if swapped_roles else logits
        ta, tb = targets(len(spans[0]), indices, a.device)
        pa, pb = a.argmax(1), b.argmax(1)
        matched = ta < len(indices)
        hits["matched"] += int((pa[matched] == ta[matched]).sum()) + int((pb == tb).sum())
        counts["matched"] += 2 * len(indices)
        for left, right in enumerate(indices):
            da = spans[0][right][1] - spans[0][right][0]
            db = spans[1][left][1] - spans[1][left][0]
            if max(da, db) >= .6 * SR and max(da, db) >= 1.2 * min(da, db):
                hits["long_mismatched_duration"] += int(pa[right] == left) + int(pb[left] == right)
                counts["long_mismatched_duration"] += 2
        if omitted is not None:
            role = "unmatched_student_query" if swapped_roles else "unmatched_teacher_query"
            rejected = int(pa[omitted] == ta[omitted])
            hits["omission_rejected"] += rejected
            counts["omission_rejected"] += 1
            hits[role] += rejected
            counts[role] += 1
            hits["after_omission"] += int(pa[omitted + 1] == ta[omitted + 1])
            counts["after_omission"] += 1
    metrics = {key: hits[key] / n for key, n in counts.items()}
    metrics["selection_score"] = float(np.mean([metrics[key] for key in SELECTION_METRICS if key in metrics]))
    metrics["counts"] = dict(counts)
    return metrics


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(args):
    train_manifest = args.data / "train.jsonl"
    dev_manifest = args.dev_data / "directed_pairs.jsonl"
    training, dev = list(records(train_manifest)), list(records(dev_manifest))
    if not training or not dev or any(row["sample_rate"] != SR for row in (*training, *dev)):
        raise ValueError("Training and development require nonempty 48 kHz pair manifests")
    assert_pair_splits_disjoint(training, dev)

    config = {"format": FORMAT, "training_protocol": TRAINING_PROTOCOL,
              "seed": args.seed, "learning_rate": args.learning_rate,
              "dev_pairs_per_song": args.dev_pairs_per_song,
              "rejoin_weight": args.rejoin_weight,
              "base_checkpoint": str(args.init_checkpoint.resolve()),
              "base_sha256": sha256(args.init_checkpoint),
              "train_manifest_sha256": sha256(train_manifest),
              "dev_manifest_sha256": sha256(dev_manifest)}
    args.run_dir.mkdir(parents=True, exist_ok=True)
    last_path = args.run_dir / "last.pt"
    upgrading = False
    if args.resume:
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        previous_config = dict(saved["config"])
        previous_config.setdefault("rejoin_weight", 0.0)
        upgrading = "training_protocol" not in previous_config
        if upgrading:
            previous_config["training_protocol"] = TRAINING_PROTOCOL
        if previous_config != config:
            raise ValueError("Resume requires the same inputs and training settings")
    elif any(args.run_dir.iterdir()):
        raise FileExistsError("Run directory is not empty. Use --resume or a new run directory.")
    else:
        saved = None
        (args.run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rt = runtime(args.init_checkpoint, args.device)
    if rt.model.features != "dual-cvec":
        raise ValueError("Syllable training requires a dual-ContentVec AAFA checkpoint")
    rt.model.eval().requires_grad_(False)
    model = SyllableMatcher(rt.model.base.dim).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    step, best = 0, -1.0
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        if not upgrading:
            best = saved["best_score"]
    if step >= args.steps:
        print(f"Already trained through step {step}.", flush=True)
        return

    validation = list(validation_pairs(dev, args.dev_pairs_per_song, rt, args.seed))
    if not validation or not any(case[3] is not None for case in validation):
        raise ValueError("Development selection needs both matched and omitted syllables")
    if upgrading:
        print("Resuming weights and optimizer with balanced roles and restarting checkpoint selection.",
              flush=True)
    print(f"Training pairs {len(training)}. Prepared {len(validation)} dev windows.", flush=True)
    losses = []
    unmatched_queries = Counter()
    with tqdm(total=args.steps, initial=step, unit="step") as progress:
        while step < args.steps:
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, step]))
            for _ in range(64):
                row = training[int(rng.integers(len(training)))]
                syllables = choose_window(row, rng)
                if syllables is not None:
                    break
            else:
                raise ValueError("Could not find a usable syllable window")
            waves, spans, indexes, omitted = episode(row, syllables, rng, omit=step % 3 == 0, augment=True)
            # Alternate roles before encoding so both projections see deleted counterparts.
            swapped_roles = step % 2 == 1
            pair = features(rt, waves[::-1], spans[::-1]) if swapped_roles else features(rt, waves, spans)
            loss = episode_loss(model, pair, indexes, swapped_roles=swapped_roles,
                                omitted=omitted, rejoin_weight=args.rejoin_weight)
            if omitted is not None:
                role = "student" if swapped_roles else "teacher"
                unmatched_queries[role] += 1
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at step {step + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            step += 1
            progress.update()
            if step % args.eval_every != 0 and step != args.steps:
                continue
            result = evaluate(model, validation)
            result.update(step=step, mean_training_loss=float(np.mean(losses)),
                          training_unmatched_queries=dict(unmatched_queries))
            losses.clear()
            unmatched_queries.clear()
            improved = result["selection_score"] > best
            best = max(best, result["selection_score"])
            state = {"config": config, "step": step, "best_score": best, "model": model.state_dict(),
                     "embedding_dim": rt.model.base.dim, "optimizer": optimizer.state_dict(),
                     "validation": result}
            if improved:
                save(args.run_dir / "best.pt", state)
            save(last_path, state)
            if upgrading:
                (args.run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
                upgrading = False
            with (args.run_dir / "validation.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, allow_nan=False) + "\n")
            progress.write(json.dumps(result, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--dev-data", required=True, type=Path)
    parser.add_argument("--init-checkpoint", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=2_000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--dev-pairs-per-song", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--rejoin-weight", type=float, default=0.0,
                        help="Additional loss for confusing the first surviving syllable with no match")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if (min(args.steps, args.eval_every, args.dev_pairs_per_song) < 1 or args.seed < 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Steps, evaluation interval, dev pair count, and learning rate must be positive")
    if not math.isfinite(args.rejoin_weight) or args.rejoin_weight < 0:
        parser.error("Rejoin weight must be finite and nonnegative")
    train(args)


if __name__ == "__main__":
    main()
