"""Same real pairs, edits, initialization and optimizer; first-use and steady-state timings separated."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from .acceleration import configure
from .synthetic_data import BASE, POOL, SEED, schedule
from .dataset import OUT, records, dump
from .features import Features
from .replay import prepare_example, edit_schedule
from .robust_model import EditModel, Runtime, training_loss


def optimizer(model):
    return torch.optim.AdamW(
        [
            {
                "params": [p for p in model.base.parameters() if p.requires_grad],
                "lr": 8e-5,
            },
            {"params": [model.offset], "lr": 0.002},
        ],
        weight_decay=0.01,
    )


def wait_clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def evaluate(mode, cache, label, rows, warm_rows, planned, initial, folder):
    torch.manual_seed(SEED)
    model = EditModel("cuda")
    model.restore(initial)
    model.eval()
    rt = Runtime("cuda", model, acceleration=mode, teacher_cache=cache)
    opt = optimizer(model)
    params = [p for p in model.parameters() if p.requires_grad]
    started = wait_clock()
    first_compile_seconds = None
    for i, row in enumerate(
        tqdm(warm_rows, desc=label + " warmup", ascii=True, dynamic_ncols=True)
    ):
        fa, fb, labs, edit, _, _ = prepare_example(rt, row, planned, 0, SEED)
        opt.zero_grad(set_to_none=True)
        before = wait_clock()
        loss = training_loss(model, fa, fb.cvec, fb.mel, labs, edit)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        elapsed = wait_clock() - before
        if i == 0:
            first_compile_seconds = elapsed
    warm_seconds = wait_clock() - started
    # Reset parameters AND optimizer after warmup: all measured paths start from the same weights.
    model.restore(initial)
    opt = optimizer(model)
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    losses = []
    prepared = []
    trained = []
    begin = wait_clock()
    for row in tqdm(rows, desc=label + " timed", ascii=True, dynamic_ncols=True):
        start = wait_clock()
        fa, fb, labs, edit, _, _ = prepare_example(rt, row, planned, 0, SEED)
        middle = wait_clock()
        opt.zero_grad(set_to_none=True)
        loss = training_loss(model, fa, fb.cvec, fb.mel, labs, edit)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite benchmark loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        end = wait_clock()
        prepared.append(middle - start)
        trained.append(end - middle)
    total = wait_clock() - begin
    weights = {
        k: v.detach().cpu().clone()
        for k, v in model.named_parameters()
        if v.requires_grad
    }
    report = {
        "mode": mode,
        "teacher_cache": cache,
        "pairs": len(rows),
        "seconds": total,
        "pairs_per_second": len(rows) / total,
        "mean_prepare_seconds": float(np.mean(prepared)),
        "mean_train_seconds": float(np.mean(trained)),
        "first_warmup_train_seconds": first_compile_seconds,
        "warmup_seconds": warm_seconds,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "cache_hits": rt.fs.cache_hits,
        "cache_misses": rt.fs.cache_misses,
        "losses": losses,
    }
    dump(folder / (label + ".json"), report)
    del opt, model, rt, loss, fa, fb
    gc.collect()
    torch.cuda.empty_cache()
    return report, weights


def check_kernels(initial, sample, planned, folder):
    model = EditModel("cuda")
    model.restore(initial)
    model.eval()
    rt = Runtime("cuda", model)
    comparisons = []
    for row in sample:
        fa, fb, labs, edit, _, _ = prepare_example(rt, row, planned, 0, SEED)
        values = []
        gradients = []
        times = []
        for mode in ("off", "torch", "triton"):
            configure(model, mode)
            model.zero_grad(set_to_none=True)
            before = wait_clock()
            loss = training_loss(model, fa, fb.cvec, fb.mel, labs, edit)
            loss.backward()
            after = wait_clock()
            times.append(after - before)
            values.append(float(loss.detach()))
            gradients.append(
                torch.cat(
                    [
                        p.grad.detach().float().flatten()
                        for p in model.parameters()
                        if p.grad is not None
                    ]
                )
            )
            print(
                f"parity {mode}: {after - before:.3f}s (includes first-use compilation)",
                flush=True,
            )
        record = {
            "id": row["id"],
            "loss": values,
            "forward_backward_seconds_including_first_compile": times,
            "grad_relative_l2": [],
            "grad_max_abs": [],
        }
        for j in (1, 2):
            diff = gradients[j] - gradients[0]
            record["grad_relative_l2"].append(
                float(diff.norm() / gradients[0].norm().clamp_min(1e-10))
            )
            record["grad_max_abs"].append(float(diff.abs().max()))
            if (
                abs(values[j] - values[0]) > 1e-4
                or record["grad_relative_l2"][-1] > 0.002
            ):
                raise ValueError(f"Parity failed: {record}")
        comparisons.append(record)
    dump(folder / "parity.json", comparisons)
    del model, rt
    gc.collect()
    torch.cuda.empty_cache()
    return comparisons


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=12)
    p.add_argument("--out", type=Path, default=OUT / "speed_comparison")
    p.add_argument(
        "--modes",
        nargs="+",
        default=["original", "cache_only", "gpu", "triton"],
        choices=["original", "cache_only", "gpu", "triton"],
    )
    args = p.parse_args()
    if args.pairs < 1 or args.warmup < 1:
        raise ValueError("Positive counts required")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    pool = list(records(BASE / POOL))
    full = schedule(pool)
    planned = edit_schedule(full, SEED, 0)
    # Systematic subsample across the full 10k curriculum, not 200 copies of one easy shape.
    indices = np.linspace(0, len(full) - 1, args.pairs + args.warmup, dtype=int)
    warm_rows = [full[i] for i in indices[: args.warmup]]
    rows = [full[i] for i in indices[args.warmup :]]
    torch.manual_seed(SEED)
    m = EditModel("cuda")
    m.init_v2(
        torch.load(
            OUT / "copyvocal_train" / "last.pt", map_location="cpu", weights_only=True
        )
    )
    initial = m.state()
    del m
    fingerprint = hashlib.sha256(
        json.dumps([r["id"] for r in rows]).encode()
    ).hexdigest()
    meta = {
        "pair_ids": [r["id"] for r in rows],
        "selection_sha256": fingerprint,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "warmup": len(warm_rows),
        "note": "All timings include audio reading and online augmentation. Timed cache paths are warm; build cost separate. No original training checkpoints are updated.",
    }
    dump(folder / "setup.json", meta)
    print(
        "Checking loss/backward equivalence, including actual Triton compilation...",
        flush=True,
    )
    check_kernels(initial, warm_rows[:3], planned, folder)
    cached = Features("cuda", cache=True)
    start = wait_clock()
    for r in tqdm(warm_rows + rows, desc="Build teacher cache", ascii=True):
        cached.get({"path": BASE / r["a"]}, "cvec")
    build = {
        "seconds": wait_clock() - start,
        "hits": cached.cache_hits,
        "misses": cached.cache_misses,
    }
    del cached
    gc.collect()
    torch.cuda.empty_cache()
    dump(folder / "cache_build.json", build)
    choices = {
        "original": ("off", False),
        "cache_only": ("off", True),
        "gpu": ("torch", True),
        "triton": ("triton", True),
    }
    results = {}
    reference = None
    for name in args.modes:
        mode, cache = choices[name]
        r, weights = evaluate(
            mode, cache, name, rows, warm_rows, planned, initial, folder
        )
        results[name] = r
        if reference is None:
            reference = (np.array(r["losses"]), weights)
        else:
            r["trajectory_max_abs_loss_delta"] = float(
                np.max(np.abs(np.array(r["losses"]) - reference[0]))
            )
            difference = torch.cat(
                [(weights[k] - reference[1][k]).flatten() for k in weights]
            )
            base = torch.cat([v.flatten() for v in reference[1].values()])
            r["final_parameters_relative_l2"] = float(difference.norm() / base.norm())
            r["final_parameters_max_abs"] = float(difference.abs().max())
            dump(folder / (name + ".json"), r)
        print(name, round(r["pairs_per_second"], 3), "pairs/s", flush=True)
    dump(
        folder / "summary.json",
        {
            "cache_build": build,
            "results": {
                k: {key: v for key, v in r.items() if key != "losses"}
                for k, r in results.items()
            },
        },
    )


if __name__ == "__main__":
    main()
