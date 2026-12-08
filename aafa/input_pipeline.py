"""Bounded, ordered CPU look-ahead. No CUDA or model calls run on worker threads."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import json
import numpy as np
import soundfile as sf
import soxr
from .augmentation import student_augment
from .synthetic_data import BASE, rank, bucket
from .voiced_edits import choose_units, units_from_phones, edit_wave, alternate_labels


def prepare_audio(
    row, planned_kind, epoch, seed, base=BASE, *, phone_type_language=None
):
    base = Path(base)
    lab = json.loads((base / row["label"]).read_text(encoding="utf8"))
    rng = np.random.default_rng(int(rank(seed, f"voiced:{epoch}:{row['id']}")[:16], 16))
    w, sr = sf.read(base / row["b"], dtype="float32")
    w, _ = student_augment(
        w, sr, lab["phones_samples"], rng, pure_gap=bucket(row) == "gap_only"
    )
    labs, edit = [lab], None
    kind = planned_kind
    counts = Counter()
    if kind != "clean":
        pair = choose_units(w, units_from_phones(lab["phones_samples"], sr), sr, rng)
        if pair is None:
            counts["ineligible_" + kind] += 1
            kind = "clean"
        else:
            w, edit = edit_wave(w, *pair, kind, sr)
            labs = alternate_labels(lab, edit)
    if phone_type_language is not None:
        from .phone_types import (
            phone_type_intervals_from_phones,
            phone_boundary_intervals_from_phones,
        )

        for item in labs:
            item["phone_type_intervals_samples"] = phone_type_intervals_from_phones(
                lab["phones_samples"], phone_type_language, edit
            )
            item["phone_boundary_intervals_samples"] = phone_boundary_intervals_from_phones(
                lab["phones_samples"], phone_type_language, edit
            )
    counts["edit_" + kind] += 1
    counts["bucket_" + bucket(row)] += 1
    return soxr.resample(w, sr, 48000).astype("float32"), labs, edit, kind, counts


@contextmanager
def audio_stream(
    rows, planned, epoch, seed, start=0, workers=2, *, base=BASE,
    phone_type_language=None,
):
    """Yield original indices in order; restarting at a saved cursor reproduces every edit."""
    if not 0 <= workers <= 8 or not 0 <= start <= len(rows):
        raise ValueError("workers must be 0..8 and start must be a valid cursor")
    if workers == 0:
        yield (
            (
                i,
                rows[i],
                prepare_audio(
                    rows[i], planned.get(rows[i]["id"], "clean"), epoch, seed, base,
                    phone_type_language=phone_type_language,
                ),
            )
            for i in range(start, len(rows))
        )
        return
    # Resolve librosa's lazy module imports before concurrent first use. Each sample
    # uses its own deterministic NumPy Generator; no shared RNG or CUDA state.
    from librosa.effects import pitch_shift  # noqa: F401

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="aafa-audio")
    pending = deque()
    next_index = start

    def submit():
        nonlocal next_index
        if next_index < len(rows):
            i = next_index
            row = rows[i]
            next_index += 1
            pending.append(
                (
                    i,
                    row,
                    pool.submit(
                        prepare_audio, row,
                        planned.get(row["id"], "clean"), epoch, seed, base,
                        **({"phone_type_language": phone_type_language}
                           if phone_type_language is not None else {}),
                    ),
                )
            )

    try:
        for _ in range(workers * 2):
            submit()

        def consume():
            while pending:
                i, row, future = pending.popleft()
                result = (
                    future.result()
                )  # A read/augmentation error is never silently skipped.
                submit()
                yield i, row, result

        yield consume()
    finally:
        for _, _, f in pending:
            f.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
