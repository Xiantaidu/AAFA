"""Train AAFA's paired-audio adapter with deterministic synthetic vocal edits."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
import soxr
import torch
from .augmentation import student_augment
from .synthetic_data import BASE, POOL, SEED, bucket, prepare, rank, schedule
from .paired_model import FORMAT, VocalAdapter, lookup, supervision_loss
from .dataset import OUT, dump, records
from .features import Features, Feat, LAYER, SR, extent
from .evaluation import summary


def student_features(fs, base, row, lab, rng, aug):
    fa = fs.get({"path": base / row["a"]}, "cvec")
    w, sr = sf.read(base / row["b"], dtype="float32")
    if (
        sr != lab["sample_rate"]
        or abs(fa.duration - lab["a_frames"] / sr) > 1.5 / SR
        or len(w) != lab["b_frames"]
        or w.ndim != 1
        or row["id"] != lab["id"]
    ):
        raise ValueError("Label/audio disagreement: " + row["id"])
    y, tags = student_augment(
        w,
        sr,
        lab["phones_samples"],
        rng,
        pure_gap=bucket(row) == "gap_only",
        enabled=aug,
    )
    y = soxr.resample(y, sr, SR).astype("float32")
    x, t = fs.extract(y, "mel")
    fb = Feat(x.astype("float16").astype("float32"), t, len(y) / SR, extent(y))
    return fa, fb, tags


@torch.no_grad()
def prediction(net, fa, fb, grid, threshold=0.5):
    sim, teacher, student = net(fa, fb)
    return lookup(
        sim.float().cpu().numpy(),
        fa,
        fb,
        (teacher.sigmoid() >= threshold).cpu().numpy(),
        (student.sigmoid() >= threshold).cpu().numpy(),
        grid,
    )


def validation(fs, net, smoke):
    rows = [r for r in records(OUT / "pairs.jsonl") if r["split"] == "valid"]
    if smoke:
        rows = list({r["song"]: r for r in rows}.values())
    result = {}
    for name, v in [("clean", "orig"), ("student_plus_5", "p5")]:
        estimates = []
        for r in rows:
            fa = fs.get(r["a"], "cvec")
            fb = fs.get(r["b"], "mel", v)
            at, bt = np.asarray(r["anchors"]).T
            z = prediction(net, fa, fb, at)
            estimates.append((r, np.abs(z - bt) * 1000))
        result[name] = summary(estimates)
    from .synthetic_validation import gap_challenge

    result["known_pause"] = gap_challenge(fs, net, rows, prediction)
    return result


def checkpoint(path, ck):
    tmp = path.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def train(args):
    if args.epochs is None:
        args.epochs = 1 if args.smoke else 7
    if (
        min(args.epochs, args.save_every) < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or (args.stop_after is not None and args.stop_after < 1)
    ):
        raise ValueError("epochs, lr, save-every and stop-after must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    base = args.data.resolve()
    poolfile = base / POOL
    if not poolfile.exists():
        prepare(base)
    pool = list(records(poolfile))
    fingerprint = hashlib.sha256(poolfile.read_bytes()).hexdigest()
    config = {
        "format": FORMAT,
        "pool_sha256": fingerprint,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "augmentation": args.augment,
        "smoke": args.smoke,
        "schedule": "2k-gap+8k-vowel-v1",
        "validation": "clean, fixed student +5 and fixed held-out internal pause controls; weighted checkpoint score v1",
    }
    mix = json.loads((base / "copyvocal_mix.json").read_text(encoding="utf8"))
    if (
        fingerprint != mix["pool_sha256"]
        or sum(bucket(r) == "gap_only" for r in pool) != 2000
        or any(r["split"] != "train" for r in pool)
    ):
        raise ValueError(
            "Unexpected or changed synthetic pool; rebuild it with python -m aafa.synthetic_data"
        )
    run = (
        args.run_dir or OUT / ("copyvocal_smoke" if args.smoke else "copyvocal_train")
    ).resolve()
    last = run / "last.pt"
    if args.resume and (args.init_adapter or not last.is_file()):
        raise ValueError("Resume requires last.pt and no --init-adapter")
    if not args.resume and run.exists() and any(run.iterdir()):
        raise FileExistsError(
            f"Run directory is not empty: {run}; specify --resume or a new --run-dir"
        )
    run.mkdir(exist_ok=True, parents=True)
    fs = Features(device=args.device, cache=False)
    net = VocalAdapter(fs.device)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    ep = start = steps = 0
    hist = []
    counts = Counter()
    sums = Counter()
    augs = Counter()
    best = None
    if args.init_adapter:
        net.restore(args.init_adapter)
    if args.resume:
        ck = torch.load(last, weights_only=True, map_location="cpu")
        if ck["config"] != config:
            raise ValueError("Run configuration/manifest differs from checkpoint")
        net.load_small(ck)
        opt.load_state_dict(ck["optimizer"])
        ep, start, steps = ck["epoch"], ck["cursor"], ck["steps"]
        counts.update(ck["counts"])
        sums.update(ck["sums"])
        augs.update(ck["augmentations"])
        hist = ck["history"]
        best = ck["best"]
        print("resuming", ep, start, "global", steps, flush=True)
    else:
        dump(
            run / "config.json",
            {
                **config,
                "trainable": sum(p.numel() for p in params),
                "device": str(fs.device),
                "base": str(base),
                "initial_adapter": str(args.init_adapter)
                if args.init_adapter
                else None,
            },
        )

    def save(epoch, cursor):
        checkpoint(
            last,
            {
                "format": FORMAT,
                "cvec_layer": LAYER,
                "config": config,
                "trainable": net.small_state(),
                "optimizer": opt.state_dict(),
                "epoch": epoch,
                "cursor": cursor,
                "steps": steps,
                "counts": dict(counts),
                "sums": dict(sums),
                "augmentations": dict(augs),
                "history": hist,
                "best": best,
            },
        )

    made = 0
    for epoch in range(ep, args.epochs):
        rows = schedule(pool, epoch, args.seed, args.smoke)
        net.eval()
        net.proj.train()
        net.teacher_support.train()
        net.student_support.train()
        for i in range(start, len(rows)):
            row = rows[i]
            lab = json.loads((base / row["label"]).read_text(encoding="utf8"))
            rng = np.random.default_rng(
                int(rank(args.seed, f"{epoch}:{row['id']}")[:16], 16)
            )
            fa, fb, tags = student_features(
                fs, base, row, lab, rng, args.augment == "vocal-safe"
            )
            augs.update(tags)
            total = args.epochs * len(rows)
            warm = min(250, max(1, total // 10))
            factor = (
                (steps + 1) / warm
                if steps < warm
                else 0.15
                + 0.85
                * (1 + math.cos(math.pi * (steps - warm) / max(1, total - warm)))
                / 2
            )
            opt.param_groups[0]["lr"] = args.lr * factor
            opt.zero_grad(set_to_none=True)
            loss, metrics = supervision_loss(net(fa, fb), fa.t, fb.t, lab)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss: " + row["id"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
            made += 1
            counts[bucket(row)] += 1
            sums.update(metrics)
            if steps % 100 == 0:
                print(
                    f"epoch {epoch + 1}: {i + 1}/{len(rows)} loss={loss.item():.4f}",
                    flush=True,
                )
            if i + 1 < len(rows) and (
                steps % args.save_every == 0 or made == args.stop_after
            ):
                save(epoch, i + 1)
            if made == args.stop_after and i + 1 < len(rows):
                print("stopped at saved checkpoint:", last, flush=True)
                return
        net.eval()
        report = validation(fs, net, args.smoke)
        cc = report["clean"]["song_macro"]
        record = {
            "epoch": epoch + 1,
            "steps": steps,
            "training_counts": dict(counts),
            "augmentations": dict(augs),
            "mean_timing_loss": sums["timing"] / len(rows),
            "mean_support_loss": sums["support"] / len(rows),
            "gap_frames": {
                k: int(sums[k])
                for k in ("unmatched_teacher_frames", "unmatched_student_frames")
            },
            "validation": report,
        }
        hist.append(record)
        dump(run / f"epoch-{epoch + 1:02}.json", record)
        # Missed/muted anchors count against hit50; low coverage cannot improve this by omission.
        g = report["known_pause"]
        gap_score = (
            g["teacher_gap_mute_recall"]
            + g["matched_hit50"]
            + (1 - g["student_gap_leak_fraction"]) * g["matched_coverage"]
        ) / 3
        score = (
            0.5 * cc["hit50"]
            + 0.25 * report["student_plus_5"]["song_macro"]["hit50"]
            + 0.25 * gap_score,
            cc["coverage"],
            -cc["mae_ms"] if cc["mae_ms"] is not None else -1e12,
        )
        if best is None or score > tuple(best):
            best = list(score)
            checkpoint(
                run / "best.pt",
                {
                    "format": FORMAT,
                    "cvec_layer": LAYER,
                    "trainable": net.small_state(),
                    "epoch": epoch + 1,
                    "smoke": args.smoke,
                },
            )
        counts.clear()
        augs.clear()
        sums.clear()
        start = 0
        save(epoch + 1, 0)
        print("epoch", epoch + 1, "validation", cc, "checkpoint", last, flush=True)
        if made == args.stop_after:
            return


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=BASE)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--lr", type=float, default=0.00025)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--augment", choices=["vocal-safe", "none"], default="vocal-safe")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-adapter", type=Path)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="50 steps/epoch (10+40), validate on one real pair per song",
    )
    p.add_argument("--stop-after", type=int, help="Save and return after N new steps")
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
