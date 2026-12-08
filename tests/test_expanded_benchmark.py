import numpy as np
import pytest
from aafa.expanded_benchmark import choose_sites, following_anchor, totals
from aafa.features import SR
from aafa.voiced_edits import Unit, edit_wave


def test_multiple_sites_are_deterministic_nonoverlapping_and_scorable():
    times = [(0.6, 0.85), (1.1, 1.5), (1.9, 2.6), (3.0, 3.4), (3.8, 4.1)]
    units = [
        Unit(f"phone-{i}", round(a * SR), round(b * SR), round(a * SR), round(b * SR))
        for i, (a, b) in enumerate(times)
    ]
    anchors = [[t, t] for t in np.arange(0.2, 4.9, 0.1)]
    wav = np.full(5 * SR, 0.1, dtype="float32")
    sites = choose_sites(wav, units, anchors, "fixed", 3)
    assert sites == choose_sites(wav, units, anchors, "fixed", 3) and len(sites) == 3
    for i, (target, donor) in enumerate(sites):
        assert target.name != donor.name
        assert all(
            target.b1 <= other.b0 or target.b0 >= other.b1 for other, _ in sites[:i]
        )
        assert following_anchor(anchors, target.b0, SR) and following_anchor(
            anchors, target.b1, SR
        )
        for kind in ("extra", "missing"):
            _, edit = edit_wave(wav, target, donor, kind, SR)
            assert edit.kind == kind and len(edit.warp_anchors(anchors)) > 0
    assert choose_sites(wav, units, [], "fixed", 3) == []


def test_denominator_counts_abstention_and_reused_pair_explicitly():
    rows = [
        dict(
            pair="same",
            song="song",
            kind="extra",
            hit50=0.9,
            coverage=1.0,
            reject_and_rejoin=v,
            next_hit50=v,
            extra_student_rejected=1.0,
        )
        for v in (1.0, 0.0, 0.0)
    ]
    report = totals(rows)
    assert report["cases"] == 3 and report["pairs"] == 1 and report["songs"] == 1
    assert report["joint_success"] == 1 and report["joint_rate"] == 1 / 3
    with pytest.raises(KeyError):
        totals([{k: v for k, v in rows[0].items() if k != "reject_and_rejoin"}])
