from collections import Counter
import numpy as np
import torch
from aafa.augmentation import student_augment
from aafa.synthetic_data import BASE, POOL, QUOTAS, bucket, elsewhere, schedule
from aafa.paired_model import correspondence, supervision_loss, lookup
from aafa.dataset import records
from aafa.features import Feat


def test_real_curriculum_fixed_pure_set_and_rotation():
    import pytest

    if not (BASE / POOL).is_file():
        pytest.skip("build the synthetic training pool first")
    pool = list(records(BASE / POOL))
    one, two = schedule(pool), schedule(pool, 1)
    assert Counter(map(bucket, one)) == Counter(QUOTAS) and Counter(
        map(bucket, two)
    ) == Counter(QUOTAS)

    def pure(rows):
        return {r["id"] for r in rows if bucket(r) == "gap_only"}

    assert pure(pool) == pure(one) == pure(two) and len(pure(pool)) == 2000
    assert len({r["id"] for r in one}) == 10000 and {r["id"] for r in one} != {
        r["id"] for r in two
    }
    assert [r["id"] for r in one] == [
        r["id"] for r in records(BASE / "copyvocal_epoch_01.jsonl")
    ]
    assert len(schedule(pool, smoke=True)) == 50


def test_gap_plus_a_different_vowel():
    def op(k, i):
        return [k, 0, 1, 0, 1, i]

    assert not elsewhere([op("vowel", 5), op("pause_delete", 5)])
    assert elsewhere([op("pause_delete", 5), op("vowel", 8)])


def test_augmentation_preserves_time_guards_consonants_and_pause():
    sr = 16000
    t = np.arange(sr) / sr
    w = (0.25 * np.sin(t * 2 * np.pi * 210)).astype("float32")
    w[8000:9500] = 0
    ph = [
        ["k", 0, 1600, 0, 1600],
        ["a", 1600, 8000, 1600, 8000],
        ["n", 9500, 10500, 9500, 10500],
        ["e", 10500, 16000, 10500, 16000],
    ]
    before = w.copy()
    guard = round(0.018 * sr)
    mask = np.ones(len(w), bool)
    mask[1600 + guard : 8000 - guard] = False
    mask[10500 + guard : 16000 - guard] = False
    y, tags = student_augment(w, sr, ph, np.random.default_rng(0))
    y2, t2 = student_augment(w, sr, ph, np.random.default_rng(0))
    assert tags == t2 and tags != ("clean",)
    assert (
        np.array_equal(y, y2)
        and np.array_equal(w, before)
        and np.array_equal(y[mask], w[mask])
        and np.any(y != w)
    )
    assert student_augment(w, sr, ph, np.random.default_rng(0), pure_gap=True)[0] is w


def test_null_masks_and_gradients_in_both_directions():
    # Matching prefix, teacher-only then student-only tail of the pause, matching suffix.
    seg = [
        ["copy", 0, 40, 0, 40, -1],
        ["pause_delete", 40, 60, 40, 40, 1],
        ["pause_new", 60, 60, 40, 70, 2],
        ["copy", 60, 100, 70, 110, -1],
    ]
    t = (np.arange(10) * 10 + 5) / 1000
    s = (np.arange(11) * 10 + 5) / 1000
    pa, ga = correspondence(seg, t, 1000)
    pb, gb = correspondence(seg, s, 1000, True)
    assert (
        np.isnan(pa[4:6]).all()
        and np.isnan(pb[4:7]).all()
        and pa[6] == 0.075
        and pb[7] == 0.065
    )
    sim = torch.zeros((10, 11), requires_grad=True)
    a = torch.zeros(10, requires_grad=True)
    b = torch.zeros(11, requires_grad=True)
    loss, met = supervision_loss(
        (sim, a, b), t, s, {"segments_samples": seg, "sample_rate": 1000}
    )
    loss.backward()
    assert met["unmatched_teacher_frames"] == 2 and met["unmatched_student_frames"] == 3
    assert not sim.grad[4:6].count_nonzero() and not sim.grad[:, 4:7].count_nonzero()
    assert (
        (a.grad[4:6] > 0).all() and (b.grad[4:7] > 0).all() and (b.grad[:4] < 0).all()
    )
    assert (
        sim.grad[8, 1] > 0
    )  # never give a positive matching target on the other side of a gap


def test_renderer_uses_teacher_grid_and_never_fills_null_islands():
    t = (np.arange(10) + 0.5) / 100
    s = t.copy()
    ft = Feat(np.eye(10), t, 0.1, (0, 0.1))
    fs = Feat(np.eye(10), s, 0.1, (0, 0.1))
    ta = np.ones(10, bool)
    sb = ta.copy()
    ta[3:5] = False
    sb[6:8] = False
    q = np.arange(0.005, 0.099, 0.001)
    z = lookup(np.eye(10), ft, fs, ta, sb, q)
    assert np.all(np.isnan(z[(q > 0.03) & (q < 0.05)]))
    assert not np.any((z > 0.05500001) & (z < 0.08499999))
    v = z[np.isfinite(z)]
    assert len(v) > 0 and (np.diff(v) >= 0).all()
    assert np.isnan(lookup(np.eye(10), ft, fs, ta, sb & False, q)).all()


def test_default_seven_epochs_cover_the_pool():
    from collections import Counter
    import math
    import pytest

    if not (BASE / POOL).is_file():
        pytest.skip("build the pool first")
    counts = Counter(bucket(r) for r in records(BASE / POOL))
    # Bucket windows advance exactly by their quota every epoch.
    assert max(math.ceil(counts[k] / quota) for k, quota in QUOTAS.items()) == 7


def test_pair_training_rejects_nonfinite_learning_rate():
    from types import SimpleNamespace

    import pytest

    from aafa.paired_train import train

    args = SimpleNamespace(
        epochs=1,
        smoke=False,
        save_every=1,
        lr=float("nan"),
        stop_after=None,
    )
    with pytest.raises(ValueError, match="epochs, lr"):
        train(args)
