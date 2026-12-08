"""Standalone command line inference for paired vocal recordings."""

import argparse
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"

import numpy as np
import torch

from .duration_decode import DurationCosts
from .features import read
from .robust_model import EditModel, Runtime, checkpoint_features, intervals


def runtime(checkpoint, device, *, decoder="affine", duration_costs=None,
            boundary_guidance_weight=0.0):
    model = None
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        model = EditModel(device, checkpoint_features(state))
        model.restore(state)
        model.eval()
    return Runtime(
        device,
        model,
        decoder=decoder,
        duration_costs=duration_costs,
        boundary_guidance_weight=boundary_guidance_weight,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    align = subparsers.add_parser("align", help="map frame times between two vocal recordings")
    weights = align.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--acoustic-only", action="store_true")
    align.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    align.add_argument("--decoder", choices=("affine", "duration"), default="affine")
    align.add_argument("--boundary-guidance-weight", type=float, default=0.25)
    align.add_argument("--duration-costs", type=Path)
    align.add_argument("--out", type=Path, required=True)
    align.add_argument("--teacher", type=Path, required=True)
    align.add_argument("--student", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)

    weight = args.boundary_guidance_weight
    if not np.isfinite(weight) or not 0.0 <= weight <= 2.0:
        parser.error("--boundary-guidance-weight must be in [0, 2]")
    if weight > 0 and args.decoder != "affine":
        parser.error("--boundary-guidance-weight currently requires --decoder affine")
    costs = None
    if args.duration_costs:
        if args.decoder != "duration":
            parser.error("--duration-costs requires --decoder duration")
        costs = DurationCosts(**json.loads(args.duration_costs.read_text(encoding="utf-8")))

    rt = runtime(
        args.checkpoint,
        args.device,
        decoder=args.decoder,
        duration_costs=costs,
        boundary_guidance_weight=weight,
    )
    teacher = read(args.teacher)
    student = read(args.student)
    axis_a, axis_b = rt.align(rt.encode(teacher, False), rt.encode(student, True))
    grid = axis_a.t
    source_times, evidence = axis_a.query(grid)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "schema": "aafa-pair-alignment-v1",
                "time_unit": "seconds",
                "frame_step_seconds": (
                    float(np.median(np.diff(grid))) if len(grid) > 1 else None
                ),
                "teacher_times": grid.tolist(),
                "source_times": [
                    None if not np.isfinite(value) else float(value)
                    for value in source_times
                ],
                "supported": np.isfinite(source_times).tolist(),
                "evidence_not_probability": evidence.tolist(),
                "teacher_intervals": intervals(axis_a),
                "student_intervals": intervals(axis_b),
                "backend": "AAFA model" if args.checkpoint else "acoustic-only",
                "features": rt.model.features if rt.model else "dual-cvec",
                "decoder": args.decoder,
                "duration_costs": vars(costs) if costs else None,
                "boundary_guidance_weight": weight,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    print(args.out)
