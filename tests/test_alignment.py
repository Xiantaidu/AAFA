import numpy as np
from aafa.alignment import decode, cosine, export
from aafa.features import Feat, extent, SR, transform
from aafa.dataset import mkanchors, OUT, records
from aafa.evaluation import errors, stats


def feat(t, active):
    return Feat(np.eye(len(t), dtype="float32"), np.asarray(t), 0.1, active)


def test_identity_and_grid():
    a = feat((np.arange(10) + 0.5) / 100, (0.0, 0.1))
    g, z = decode(cosine(a.x, a.x), a, a)
    assert np.all(np.diff(z) >= 0)
    assert len(g) == 10
    assert max(abs(g - z)) < 0.006


def test_single_side_silence_null():
    t = (np.arange(10) + 0.5) / 100
    a = feat(t, (0.02, 0.08))
    b = feat(t, (0.04, 0.09))
    g, z = decode(np.eye(10), a, b)
    assert np.isnan(z[:2]).all() and np.isnan(z[8:]).all()
    assert np.nanmin(z) >= 0.04 and np.nanmax(z) < 0.09
    assert export("a", "b", "mel", g, z)["mapping"][0][1] is None


def test_silent_audio():
    w = np.zeros(SR, dtype="float32")
    assert extent(w) == (0.0, 0.0)
    a = feat([0.005], (0.0, 0.0))
    g, z = decode(np.ones((1, 1)), a, a)
    assert np.isnan(z).all()


def test_warp_and_pitch_length():
    x = np.sin(np.arange(SR) * 2 * np.pi * 220 / SR).astype("float32")
    y, k = transform(x, "warp:7")
    assert k[0].tolist() == [0, 0] and k[-1].tolist() == [len(x) / SR, len(y) / SR]
    assert np.all(np.diff(k, axis=0) > 0)
    y, k = transform(x, "p5")
    assert len(x) == len(y) and k is None


def test_no_double_count_or_clipped_edges():
    r = {"phone_times": [[0, 0.2], [0.2, 0.5], [0.5, 1.0]]}
    assert mkanchors(r, r, 0, 0, 3, [0, 1], [0, 1]) == [[0.2, 0.2], [0.5, 0.5]]


def test_metrics_do_not_reward_dropped_anchors():
    e = errors(
        np.array([0, 0.01, 0.02]),
        np.array([np.nan, 0.02, 0.03]),
        [[0, 0.01], [0.01, 0.02]],
    )
    s = stats(e)
    assert (
        s["mapped"] == 1
        and s["hit50"] == 0.5
        and s["coverage"] == 0.5
        and s["mae_ms"] == 0
    )


def test_manifest_no_leak_and_provenance():
    import pytest

    if not (OUT / "pairs.jsonl").exists():
        pytest.skip("run aafa data first")
    seen = {}
    songs = {}
    rows = list(records(OUT / "pairs.jsonl"))
    assert rows
    for p in rows:
        assert p["teacher"] == "tifa_output/phone_times"
        assert songs.setdefault(p["song"], p["split"]) == p["split"]
        assert (p["song"] == "heartful song") == (p["split"] == "cross")
        assert (np.diff(np.asarray(p["anchors"]), axis=0) >= 0).all()
        for side in ["a", "b"]:
            assert seen.setdefault(p[side]["source_md5"], p["split"]) == p["split"]


def test_tifa_backbone_frozen_projection_gets_gradient():
    from aafa.adapter import Adapter, anchor_loss
    import torch

    torch.set_num_threads(2)
    model = Adapter("cpu")
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.proj.parameters())
    rng = np.random.default_rng(7)
    a = Feat(
        rng.normal(size=(11, 768)).astype("float32"),
        0.0125 + np.arange(11) * 0.02,
        0.24,
        (0, 0.23),
    )
    b = Feat(
        rng.normal(size=(24, 80)).astype("float32"),
        0.005 + np.arange(24) * 0.01,
        0.24,
        (0, 0.24),
    )
    sim = model(a, b)
    assert sim.shape == (11, 24)
    loss = anchor_loss(sim, a, b, [[0.05, 0.06], [0.14, 0.16], [0.19, 0.22]])
    loss.backward()
    assert torch.isfinite(loss) and model.proj[-1].weight.grad.norm() > 0
    assert all(p.grad is None for p in model.backbone.parameters())


def test_affine_decoder_accepts_a_soft_boundary_prior(monkeypatch):
    from aafa import partial_audio

    evidence = np.zeros((2, 2), dtype=np.float32)
    prior = np.array([[0.4, 0.0], [0.0, 0.3]], dtype=np.float32)
    captured = {}

    def lattice(z, opening, extension, stretch):
        captured["evidence"] = z.copy()
        captured["costs"] = (opening, extension, stretch)
        return (
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            np.zeros((2, 2), dtype=np.float32),
            2.0,
        )

    monkeypatch.setattr(partial_audio, "_lattice", lattice)
    times = np.array([0.01, 0.03])
    partial_audio.decode(evidence, times, times, boundary_prior=prior)

    np.testing.assert_array_equal(captured["evidence"], evidence + prior)
    with np.testing.assert_raises_regex(ValueError, "Boundary prior"):
        partial_audio.decode(evidence, times, times, boundary_prior=-prior)
