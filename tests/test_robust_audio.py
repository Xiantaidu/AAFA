import numpy as np
from aafa.partial_audio import _lattice, decode, OPEN, EXT, STRETCH
from aafa.voiced_edits import Unit, edit_wave, alternate_labels
from aafa.paired_model import correspondence


def test_lattice_matches_exhaustive_prefix_suffix_oracle():
    z = np.array([[1.4, -2.1, 2.2], [-1.0, 0.8, -0.4]], dtype=np.float32)
    n, m = z.shape
    via = np.full(z.shape, -np.inf)
    best = []

    def walk(i, j, k, val, matches):
        if (i, j) == (n, m):
            best.append(val)
            for a, b in matches:
                via[a, b] = max(via[a, b], val)
            return
        if i < n:
            walk(i + 1, j, 1, val - (EXT if k == 1 else OPEN), matches)
        if j < m:
            walk(i, j + 1, 2, val - (EXT if k == 2 else OPEN), matches)
        if i < n and j < m:
            walk(i + 1, j + 1, 0, val + z[i, j], matches + [(i, j)])
            if i + 1 < n:
                walk(
                    i + 2,
                    j + 1,
                    0,
                    val + 0.75 * (z[i, j] + z[i + 1, j]) - STRETCH,
                    matches + [(i + 1, j)],
                )
            if j + 1 < m:
                walk(
                    i + 1,
                    j + 2,
                    0,
                    val + 0.75 * (z[i, j] + z[i, j + 1]) - STRETCH,
                    matches + [(i, j + 1)],
                )

    walk(0, 0, 0, 0, [])
    _, _, marginal, score = _lattice(z, OPEN, EXT, STRETCH)
    np.testing.assert_allclose(score, max(best), atol=1e-5)
    np.testing.assert_allclose(marginal, via, atol=1e-5)


def ideal(left, right):
    z = np.where(np.array(left)[:, None] == np.array(right)[None, :], 5.0, -8.0)
    return decode(
        z, np.arange(len(left)) * 0.02 + 0.01, np.arange(len(right)) * 0.02 + 0.01
    )


def test_insert_delete_replace_rejoin_without_lyrics():
    pre = list(range(15))
    m = list(range(15, 26))
    post = list(range(26, 46))
    extra = list(range(101, 114))
    for x, y in [
        (pre + post, pre + extra + post),
        (pre + m + post, pre + post),
        (pre + m + post, pre + extra + post),
    ]:
        a, b = ideal(x, y)
        assert np.all(a.status[np.isin(x, m)] != 1)
        assert np.all(b.status[np.isin(y, extra)] != 1)
        k = x.index(post[0]) + 1
        j = y.index(post[0]) + 1
        pred = a.query([k * 0.02 + 0.01])[0][0]
        assert abs(pred - (j * 0.02 + 0.01)) < 0.011
        assert a.status[1:14].min() == 1


def test_literal_duplicate_does_not_make_false_unique_claim():
    x = list(range(40))
    y = x[:22] + x[10:22] + x[22:]
    a, b = ideal(x, y)
    assert np.all(a.status[12:20] == 2)
    assert np.all(b.status[12:20] != 1) and np.all(b.status[24:32] != 1)
    assert a.status[28] == 1 and abs(a.source[28] - b.t[40]) < 0.001


def test_no_matching_evidence_never_forces_either_end():
    t = np.arange(25) * 0.02 + 0.01
    u = np.arange(34) * 0.02 + 0.01
    a, b = decode(np.full((25, 34), -9.0), t, u)
    v, c = a.query(t)
    assert not np.isfinite(v).any() and not np.any(c) and not np.any(b.status == 1)


def test_edit_truth_composes_with_existing_gap_and_repeat_is_latent():
    seg = [
        ["copy", 0, 300, 0, 300, -1],
        ["pause_extend", 300, 300, 300, 350, -1],
        ["vowel", 300, 500, 350, 650, 2],
        ["copy", 500, 900, 650, 1050, -1],
    ]
    lab = {"sample_rate": 1000, "segments_samples": seg}
    w = np.sin(np.arange(1050) * 0.17).astype("float32")
    target = Unit("one", 500, 700, 650, 850)
    donor = Unit("other", 20, 240, 20, 240)
    for kind in ("extra", "missing", "replace", "repeat"):
        b, e = edit_wave(w, target, donor, kind, 1000)
        alts = alternate_labels(lab, e)
        assert len(alts) == (2 if kind == "repeat" else 1)
        assert np.array_equal(b[: e.cut0], w[: e.cut0])
        assert np.array_equal(b[e.cut0 + e.put :], w[e.cut1 :])
        for left in alts:
            ss = left["segments_samples"]
            assert ss[-1][2:5:2] == [900, len(b)]
            t, g = correspondence(ss, np.array([0.025, 0.8]), 1000)
            assert (
                abs(t[0] - 0.025) < 1e-6
                and abs(t[1] - (0.95 + (len(b) - len(w)) / 1000)) < 1e-6
            )
            assert all(i[2] == j[1] and i[4] == j[3] for i, j in zip(ss, ss[1:]))
        if kind == "missing":
            assert np.isnan(
                correspondence(alts[0]["segments_samples"], np.array([0.6]), 1000)[0][0]
            )
        if kind == "repeat":
            assert {
                round(
                    correspondence(left["segments_samples"], np.array([0.6]), 1000)[0][
                        0
                    ],
                    3,
                )
                for left in alts
            } == {0.75, 0.95}
