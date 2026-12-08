import numpy as np
import pytest
from aafa.vowel_pause import (
    SR,
    GUARD,
    quiet_regions,
    inserted_silence,
    mapped_points,
    prove,
    render,
)
from aafa.verify_vowel_pause import grid_reference


def test_insertion_and_deletion_are_not_flat_label_segments():
    sg = [
        ["copy", 0, 882, 0, 882, -1],
        ["pause_new", 882, 882, 882, 1764, 0],
        ["copy", 882, 1764, 1764, 2646, -1],
        ["pause_delete", 1764, 2205, 2646, 2646, 1],
        ["copy", 2205, 3087, 2646, 3528, -1],
    ]
    for rev, n in [(False, 3087), (True, 3528)]:
        assert np.array_equal(
            mapped_points(np.arange(0, n, 441), sg, reverse=rev),
            grid_reference(sg, n, rev),
        )
    assert (
        mapped_points([882], sg)[0] == 1764
        and mapped_points([882], sg, ends=True)[0] == 882
    )
    assert (
        mapped_points([900, 1200], sg, True).tolist() == [-1, -1]
        and mapped_points([1900], sg)[0] == -1
    )


def test_breath_not_deleted():
    rng = np.random.default_rng(6)
    noisy = rng.integers(-2000, 2000, SR, dtype="int16")
    assert quiet_regions(noisy, 0, SR) == []
    w = np.zeros(SR, dtype="int16")
    assert quiet_regions(w, 0, SR)


def test_consonants_and_guards_remain_exact_after_render():
    rng = np.random.default_rng(13)
    w = rng.integers(-4000, 4000, SR * 2, dtype="int16")
    ph = [
        ("k", 0, 4000),
        ("a", 4000, 26700),
        ("cl", 27000, 30000),
        ("i", 30000, 43800),
        ("N", 48000, 53000),
        ("e", 53000, 75000),
        ("sh", 77100, 83000),
    ]
    moras = [(0, 26700), (27000, 30000), (30000, 43800), (48000, 53000), (53000, 75000)]
    pos = np.array([k[1:] for k in ph])
    for seed in range(15):
        b, seg = render(w, ph, moras, np.random.default_rng(seed))
        pb = np.c_[
            mapped_points(pos[:, 0], seg), mapped_points(pos[:, 1], seg, ends=True)
        ]
        n, _ = prove(w, b, ph, seg, pb)
        assert n == 4
        for kind, left, h, u, v, i in seg:
            if kind == "vowel":
                assert ph[i][1] + GUARD <= left < h <= ph[i][2] - GUARD
        if seed == 0:
            b[pb[0, 0]] ^= 1
            with pytest.raises(ValueError):
                prove(w, b, ph, seg, pb)


def test_added_silence_does_not_fade_source():
    w = np.array([570, -740, 310], dtype="int16")
    block = inserted_silence(w, 1, 8000)
    assert block[0] == 570 and block[-1] == -740 and (block[140:-140] == 0).all()
    assert w.tolist() == [570, -740, 310]


def test_qa_grid_on_long_windows_copy_segment():
    n = 441000
    sg = [["copy", 0, n, 0, n, -1]]
    np.testing.assert_array_equal(
        grid_reference(sg, n, False), np.arange(0, n, 441, dtype=np.int64)
    )


def test_pure_gap_keeps_phone_lengths_and_does_not_cut_breath():
    from aafa.gap_only import choose

    w = np.zeros(2 * SR, dtype=np.int16)
    ph = [["a", 0, 20000], ["k", 42000, 43100], ["u", 43100, len(w)]]
    w[:20000] = 900
    w[42000:] = 1400
    w[20500:23000] = 2000
    i, s, e, g0, g1 = choose(w, ph, np.random.default_rng(91))
    d = e - s
    b = np.concatenate((w[:s], w[e:]))
    assert i == 0 and 23000 < s < e < 42000 and d > 0
    assert np.array_equal(w[:s], b[:s]) and np.array_equal(w[e:], b[s:])
    assert np.array_equal(w[42000:43100], b[42000 - d : 43100 - d])
    assert (g1 - d) - g0 < g1 - g0
    w[20000:42000] = 5000
    assert choose(w, ph, np.random.default_rng(91)) is None
