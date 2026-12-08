import numpy as np
from aafa.synthdata import SR, make_map, wsola, song_key, sample_pitch


def test_alias_quarantine():
    assert song_key("爱してる") == song_key("愛してる")
    assert song_key("さよならの夏~コクリコ坂から") == song_key(
        "さよならの夏~コクリコ坂から~"
    )


def test_warp_is_monotone_deterministic_and_nonuniform():
    n = SR * 3
    ph = [("s", 0, 4000), ("a", 4000, 35000), ("t", 45000, 49000), ("o", 49000, 99000)]
    x, y = make_map(n, ph, np.random.default_rng(12))
    x1, y1 = make_map(n, ph, np.random.default_rng(12))
    assert np.array_equal(x, x1) and np.array_equal(y, y1)
    r = np.diff(y) / np.diff(x)
    assert (
        r.min() < 1 < r.max()
        and x[0] == y[0] == 0
        and x[-1] == n
        and (np.diff(y) > 0).all()
    )
    assert np.allclose(np.interp(np.interp(x, x, y), y, x), x)


def test_wsola_preserves_identity_and_follows_local_time():
    rng = np.random.default_rng(44)
    n = SR * 2
    w = rng.normal(0, 0.015, n).astype("float32")
    w[int(SR * 0.75) : int(SR * 0.88)] *= 12
    x = np.array([0, SR, n])
    identity = wsola(w, x, x)
    assert len(identity) == n and np.max(np.abs(w - identity)) < 1e-6
    y = np.array([0, int(1.4 * SR), int(2.2 * SR)])
    out = wsola(w, x, y)
    assert len(out) == y[-1] and np.isfinite(out).all()
    loud = np.flatnonzero(np.abs(out) > 0.16)
    assert abs(np.median(loud) - np.interp(0.815 * SR, x, y)) < 0.035 * SR


def test_f0_does_not_voice_unvoiced_consonants():
    f = sample_pitch(
        np.arange(7), np.arange(7), np.array([220.0, 220.0, 0, 0, 0, 330.0, 330.0])
    )
    assert np.all(f[2:5] == 0) and abs(f[-1] - 330) < 0.001
