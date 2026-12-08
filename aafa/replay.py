"""On-the-fly audio edits used as optional paired-training replay."""

from .input_pipeline import prepare_audio
from .synthetic_data import BASE, bucket, rank
from .voiced_edits import KINDS


def edit_schedule(rows, seed, epoch):
    eligible = sorted(
        (row for row in rows if bucket(row) != "gap_only"),
        key=lambda row: rank(seed, f"edit:{epoch}:{row['id']}"),
    )
    per_kind = len(eligible) // 10
    return {
        row["id"]: kind
        for index, kind in enumerate(KINDS[1:])
        for row in eligible[index * per_kind : (index + 1) * per_kind]
    }


def prepare_example(runtime, row, planned, epoch, seed, *, phone_type_language=None):
    waveform, labels, edit, kind, counts = prepare_audio(
        row,
        planned.get(row["id"], "clean"),
        epoch,
        seed,
        phone_type_language=phone_type_language,
    )
    teacher = runtime.teacher({"path": BASE / row["a"]})
    student = runtime.encode(waveform, True)
    return teacher, student, labels, edit, kind, counts
