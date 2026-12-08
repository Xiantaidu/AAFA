"""AAFA paired-audio training, inference, and offline evaluation."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from .dataset import dump, records
from .paired_train import checkpoint
from .synthetic_data import BASE, POOL, SEED, rank, schedule, bucket
from .features import read
from .robust_model import (
    Runtime,
    EditModel,
    training_loss,
    intervals,
    checkpoint_features,
)
from .voiced_edits import (
    KINDS,
)
from .voiced_benchmark import benchmark, japanese
from .input_pipeline import audio_stream
from .replay import edit_schedule, prepare_example


def runtime(
    ck, device, *, decoder="affine", duration_costs=None,
    boundary_guidance_weight=0.0,
):
    model = None
    if ck:
        state = torch.load(ck, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        model = EditModel(device, checkpoint_features(state))
        model.restore(state)
        model.eval()
    return Runtime(
        device, model, decoder=decoder, duration_costs=duration_costs,
        boundary_guidance_weight=boundary_guidance_weight,
    )


def train(args):
    if not 0 <= args.workers <= 8:
        raise ValueError("--workers must be 0..8")
    run = args.run_dir.resolve()
    last = run / "last.pt"
    poolfile = BASE / POOL
    seed = SEED
    phash = hashlib.sha256(poolfile.read_bytes()).hexdigest()
    mix = json.loads((BASE / "copyvocal_mix.json").read_text(encoding="utf8"))
    pool = list(records(poolfile))
    if mix["pool_sha256"] != phash:
        raise ValueError("Unexpected data revision")
    if not args.resume and run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {run}")
    if args.resume and (args.init_v2 or not last.is_file()):
        raise ValueError("Resume requires robust last.pt in --run-dir and no --init-v2")
    saved = (
        torch.load(last, map_location="cpu", weights_only=True) if args.resume else None
    )
    saved_cfg = saved["config"] if saved else {}
    mode = args.features or (
        saved_cfg.get("features", "hybrid") if saved else "dual-cvec"
    )
    args.smoke = saved_cfg.get("smoke", False) if args.smoke is None else args.smoke
    args.epochs = (
        args.epochs
        if args.epochs is not None
        else saved_cfg.get("epochs", 1 if args.smoke else 7)
    )
    if (
        args.epochs < 1
        or args.save_every < 1
        or (args.stop_after is not None and args.stop_after < 1)
    ):
        raise ValueError("Positive counts required")
    if not args.resume and not args.init_v2:
        raise ValueError("Pass --init-v2 to start from a V2 best.pt or last.pt")
    phone_type_weight = args.phone_type_weight
    if phone_type_weight is None:
        phone_config = saved_cfg.get("phone_type_supervision", {})
        phone_type_weight = phone_config.get(
            "weight", 0.0 if args.resume else 0.10
        )
    if not np.isfinite(phone_type_weight) or phone_type_weight < 0:
        raise ValueError("--phone-type-weight must be finite and nonnegative")
    if phone_type_weight > 0 and mode != "dual-cvec":
        raise ValueError("Phone-type supervision requires dual-cvec features")
    phone_type_language = args.phone_type_language or saved_cfg.get(
        "phone_type_supervision", {}
    ).get("language", "auto")
    run.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    net = EditModel(args.device, mode)
    if phone_type_weight > 0:
        net.enable_phone_types(phone_type_weight)
    rt = Runtime(
        args.device,
        net,
        acceleration=args.acceleration,
        teacher_cache=args.teacher_cache,
    )
    dump(
        run / "performance.json",
        {
            "acceleration": args.acceleration,
            "teacher_cache": args.teacher_cache,
            "audio_workers": args.workers,
            "cvec_encoder_layers": 9,
            "note": "Execution options only; optimizer state and learning recipe unchanged.",
        },
    )
    tqdm.write(
        f"Execution: {args.acceleration}; teacher cache={'on' if args.teacher_cache else 'off'}; "
        f"audio workers={args.workers}; cvec=layers 1-9"
    )
    if args.acceleration == "triton":
        tqdm.write(
            "Triton first-use compilation can take a few minutes; subsequent steps reuse kernels."
        )
    robust_parameters = [p for p in net.base.parameters() if p.requires_grad]
    if net.phone_type_head is not None:
        robust_parameters.extend(net.phone_type_head.parameters())
    opt = torch.optim.AdamW(
        [
            {
                "params": robust_parameters,
                "lr": 8e-5,
            },
            {"params": [net.offset], "lr": 0.002},
        ],
        weight_decay=0.01,
    )
    cfg = {
        "dataset": phash,
        "epochs": args.epochs,
        "smoke": args.smoke,
        "recipe": "voiced-rejoin-v2",
        "features": mode,
        "seed": seed,
    }
    if phone_type_weight > 0:
        cfg["phone_type_supervision"] = {
            "version": "vowel-consonant-v1",
            "language": phone_type_language,
            "weight": phone_type_weight,
            "boundary_margin_seconds": 0.01,
            "unknown_label_policy": "ignore",
        }
    # Keep pre-existing hybrid runs resumable without changing their objective/optimizer order.
    if (
        saved
        and "features" not in saved_cfg
        and saved_cfg.get("recipe") == "voiced-v1"
        and mode == "hybrid"
    ):
        del cfg["features"]
        cfg["recipe"] = "voiced-v1"
    ep = cursor = step = 0
    best = None
    ct = Counter()
    origin = {}
    if args.resume:
        c = saved
        if c["config"] != cfg:
            raise ValueError("Resume configuration changed")
        net.restore(
            c["model"],
            initialize_phone_types=phone_type_weight > 0,
            load_phone_types=phone_type_weight > 0,
            load_phone_boundaries=False,
        )
        opt.load_state_dict(c["optimizer"])
        ep, cursor, step = c["epoch"], c["cursor"], c["step"]
        best = c["best"]
        ct.update(c["counts"])
        origin = c["initializer"]
    else:
        # Snapshot bytes immediately: do not keep the current training run's checkpoint file open.
        blob = args.init_v2.read_bytes()
        c = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        net.init_v2(c)
        origin = {
            "file": str(args.init_v2.resolve()),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "v2_step": c.get("steps"),
        }
        del blob, c
        dump(run / "config.json", {**cfg, "initializer": origin, "device": args.device})

    def save(e, i):
        checkpoint(
            last,
            {
                "model": net.state(),
                "optimizer": opt.state_dict(),
                "config": cfg,
                "epoch": e,
                "cursor": i,
                "step": step,
                "best": best,
                "counts": dict(ct),
                "initializer": origin,
            },
        )

    made = 0
    for e in range(ep, args.epochs):
        rows = schedule(pool, e, seed, args.smoke)
        planned = edit_schedule(rows, seed, e)
        net.eval()
        with (
            audio_stream(
                rows, planned, e, seed, start=cursor, workers=args.workers,
                phone_type_language=(
                    phone_type_language if phone_type_weight > 0 else None
                ),
            ) as pending,
            tqdm(
                total=len(rows),
                initial=cursor,
                desc=f"Train {e + 1}/{args.epochs} [{mode}]",
                unit="pair",
                ascii=True,
                dynamic_ncols=True,
                mininterval=0.6,
            ) as bar,
        ):
            for i, r, prepared in pending:
                fa, fb, labs, edit, kind, counts = encode_example(rt, r, prepared)
                ct.update(counts)
                opt.zero_grad(set_to_none=True)
                loss = training_loss(
                    net,
                    fa,
                    fb.cvec,
                    fb.mel,
                    labs,
                    edit if cfg["recipe"] == "voiced-rejoin-v2" else None,
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss on " + r["id"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in net.parameters() if p.requires_grad],
                    1.0,
                    error_if_nonfinite=True,
                )
                opt.step()
                step += 1
                made += 1
                if i == cursor or (i + 1) % 10 == 0 or i + 1 == len(rows):
                    bar.set_postfix(
                        loss=f"{loss.detach().item():.3f}", case=kind, refresh=False
                    )
                bar.update(1)
                if step % args.save_every == 0 or (
                    made == args.stop_after and i + 1 < len(rows)
                ):
                    save(e, i + 1)
                if made == args.stop_after and i + 1 < len(rows):
                    tqdm.write(f"Saved at step {step}: {last}")
                    return
        report = benchmark(
            rt,
            japanese("valid", 1 if args.smoke else 3),
            progress=True,
            description=f"Valid {e + 1}/{args.epochs}",
        )
        s = report["summary"]
        score = (
            0.40 * s["clean"]["hit50"]
            + 0.45 * np.mean([s[k].get("reject_and_rejoin", 0) for k in KINDS[1:]])
            + 0.15 * np.mean([s[k]["hit50"] for k in KINDS[1:]])
        )
        report.update(
            epoch=e + 1, steps=step, counts=dict(ct), validation_score=float(score)
        )
        dump(run / f"valid-{e + 1:02}.json", report)
        if best is None or score > best:
            best = float(score)
            checkpoint(
                run / "best.pt",
                {
                    **net.state(),
                    "epoch": e + 1,
                    "smoke": args.smoke,
                    "initializer": origin,
                },
            )
        cursor = 0
        ct.clear()
        save(e + 1, 0)
        print(
            f"Saved epoch {e + 1}; validation score={score:.3f}; checkpoint={last}",
            flush=True,
        )
        if made == args.stop_after:
            return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("train")
    s.add_argument("--init-v2", type=Path)
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument(
        "--epochs",
        type=int,
        help="default: 7 (smoke: 1); on resume reuse the saved value",
    )
    s.add_argument(
        "--features",
        choices=["dual-cvec", "hybrid"],
        help="default: dual-cvec, no Mel; on resume use checkpoint architecture",
    )
    s.add_argument("--save-every", type=int, default=250)
    s.add_argument(
        "--workers",
        type=int,
        default=2,
        help="CPU audio look-ahead workers (0 disables, max 8); does not change sample order or batch size",
    )
    s.add_argument(
        "--acceleration",
        choices=["off", "torch", "triton"],
        default="torch",
        help="off: original NumPy path; torch: GPU scores; triton: compiled GPU scores",
    )
    s.add_argument(
        "--teacher-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cache only unchanged teacher ContentVec; never reuse augmented student features",
    )
    s.add_argument(
        "--stop-after",
        type=int,
        help="Save and return after N new updates; use --resume to continue",
    )
    s.add_argument("--resume", action="store_true")
    s.add_argument(
        "--phone-type-weight", type=float,
        help="auxiliary vowel/consonant loss weight (default 0.10 for new runs; resumes retain their saved value)",
    )
    s.add_argument(
        "--phone-type-language", choices=["auto", "zh", "ja", "en"],
        help="phone inventory for vowel/consonant targets; defaults to auto",
    )
    s.add_argument("--smoke", action="store_true", default=None)
    s.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    for cmd in ("align", "bench"):
        s = sub.add_parser(cmd)
        weights = s.add_mutually_exclusive_group(required=True)
        weights.add_argument("--checkpoint", type=Path)
        weights.add_argument(
            "--acoustic-only",
            action="store_true",
            help="Compare frozen ContentVec + edit decoder, no learned TIFA branch",
        )
        s.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        s.add_argument("--decoder", choices=["affine", "duration"], default="affine")
        s.add_argument(
            "--boundary-guidance-weight", type=float, default=0.25,
            help="soft paired-boundary bonus for a checkpoint with a trained boundary head (0 disables)",
        )
        s.add_argument("--duration-costs", type=Path,
                       help="JSON object of DurationCosts parameters; requires --decoder duration")
        s.add_argument("--out", required=True, type=Path)
        if cmd == "align":
            s.add_argument("--teacher", type=Path, required=True)
            s.add_argument("--student", type=Path, required=True)
        else:
            s.add_argument(
                "--split",
                choices=["valid", "test", "cross"],
                default="test",
            )
            s.add_argument("--per-song", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.cmd == "train":
        train(args)
        return
    if (not np.isfinite(args.boundary_guidance_weight)
            or not 0.0 <= args.boundary_guidance_weight <= 2.0):
        p.error("--boundary-guidance-weight must be in [0, 2]")
    if args.boundary_guidance_weight > 0 and args.decoder != "affine":
        p.error("--boundary-guidance-weight currently requires --decoder affine")
    duration_costs = None
    if args.duration_costs:
        if args.decoder != "duration":
            p.error("--duration-costs requires --decoder duration")
        from .duration_decode import DurationCosts

        duration_costs = DurationCosts(**json.loads(args.duration_costs.read_text(encoding="utf-8")))
    rt = runtime(
        args.checkpoint, args.device, decoder=args.decoder,
        duration_costs=duration_costs,
        boundary_guidance_weight=args.boundary_guidance_weight,
    )
    if args.cmd == "bench":
        cases = japanese(args.split, args.per_song)
        res = benchmark(rt, cases)
        res.update(
            split=args.split,
            backend="edited-AAFA" if args.checkpoint else "acoustic-only",
            features=rt.model.features if rt.model else "dual-cvec",
            decoder=args.decoder,
            duration_costs=vars(duration_costs) if duration_costs else None,
            boundary_guidance_weight=args.boundary_guidance_weight,
        )
        dump(args.out, res)
        print(res["summary"], flush=True)
        return
    a, b = read(args.teacher), read(args.student)
    ax, bx = rt.align(rt.encode(a, False), rt.encode(b, True))
    g = ax.t
    z, q = ax.query(g)
    dump(
        args.out,
        {
            "schema": "aafa-pair-alignment-v1",
            "time_unit": "seconds",
            "frame_step_seconds": float(np.median(np.diff(g))) if len(g) > 1 else None,
            "teacher_times": g.tolist(),
            "source_times": [None if not np.isfinite(v) else float(v) for v in z],
            "supported": np.isfinite(z).tolist(),
            "evidence_not_probability": q.tolist(),
            "teacher_intervals": intervals(ax),
            "student_intervals": intervals(bx),
            "backend": "edited-AAFA" if args.checkpoint else "acoustic-only",
            "features": rt.model.features if rt.model else "dual-cvec",
            "decoder": args.decoder,
            "duration_costs": vars(duration_costs) if duration_costs else None,
            "boundary_guidance_weight": args.boundary_guidance_weight,
        },
    )
    print(args.out)


if __name__ == "__main__":
    main()
