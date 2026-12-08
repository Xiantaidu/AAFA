import numpy as np
import pytest
import soundfile as sf
import torch
from aafa.acceleration import acoustic_channels, configure
from aafa.features import Features, Feat
from aafa.partial_audio import pair_channels
from aafa.robust_model import EditModel, training_loss


def test_gpu_formula_matches_numpy_for_short_and_unequal_lengths():
    rng = np.random.default_rng(9)
    for n, m in ((1, 3), (37, 23), (6, 6)):
        a, b = [
            Feat(
                rng.normal(size=(t, 768)).astype("float32"),
                np.arange(t) * 0.02,
                t * 0.02,
                (0, t * 0.02),
            )
            for t in (n, m)
        ]
        np.testing.assert_allclose(
            acoustic_channels(torch.from_numpy(a.x), torch.from_numpy(b.x)).numpy(),
            pair_channels(a, b)[..., :3],
            atol=2e-6,
            rtol=1e-5,
        )


def test_teacher_cache_reuses_features_but_tracks_audio_crop_and_model(
    tmp_path, monkeypatch
):
    import aafa.features as mod

    wav = tmp_path / "a.wav"
    sf.write(wav, np.ones(4800) * 0.1, 48000)
    fs = Features("cpu", True, cache_dir=tmp_path / "cache")
    calls = []

    def extract(w, kind):
        calls.append((len(w), kind))
        return np.full((4, 768), w.mean(), np.float32), np.arange(4) * 0.02

    fs.extract = extract
    ref = {"path": wav}
    first = fs.get(ref, "cvec")
    second = fs.get(ref, "cvec", device_output=True)
    assert len(calls) == 1 and fs.cache_hits == 1 and isinstance(second.x, torch.Tensor)
    np.testing.assert_array_equal(first.x, second.x.numpy())
    fs.get({"path": wav, "crop": [0.01, 0.08]}, "cvec")
    assert len(calls) == 2
    monkeypatch.setattr(mod, "LAYER", 8)
    fs.get(ref, "cvec")
    assert len(calls) == 3
    sf.write(wav, np.ones(6000) * 0.2, 48000)
    fs.get(ref, "cvec")
    assert len(calls) == 4
    fs.extract(np.ones(4800), "cvec")
    fs.extract(np.zeros(4800), "cvec")
    assert len(calls) == 6
    assert len(list((tmp_path / "cache").rglob("*.npz"))) == 4


def test_optimized_model_gradients_and_checkpoint_layout():
    torch.set_num_threads(2)
    rng = np.random.default_rng(12)
    net = EditModel("cpu")
    state = set(net.state_dict())
    a, b = [
        Feat(
            rng.normal(size=(n, 768)).astype("float32"),
            0.01 + np.arange(n) * 0.02,
            n * 0.02,
            (0, n * 0.02),
        )
        for n in (12, 14)
    ]
    labels = [
        {
            "sample_rate": 1000,
            "segments_samples": [
                ["copy", 0, 100, 0, 100, -1],
                ["gap", 100, 100, 100, 140, -1],
                ["copy", 100, 240, 140, 280, -1],
            ],
        }
    ]
    reference_loss = training_loss(net, a, b, None, labels)
    reference_loss.backward()
    g = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
    net.zero_grad(set_to_none=True)
    configure(net, "torch")
    l2 = training_loss(net, a, b, None, labels)
    l2.backward()
    torch.testing.assert_close(l2, reference_loss, atol=2e-6, rtol=1e-5)
    for k, p in net.named_parameters():
        if k in g:
            torch.testing.assert_close(p.grad, g[k], atol=2e-6, rtol=1e-4)
    assert set(net.state_dict()) == state
    with pytest.raises(ValueError, match="CUDA"):
        configure(net, "triton")
