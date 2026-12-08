"""Regression checks for feature routing, warm starts, and the voiced-error rejoin objective."""

import numpy as np
import torch
import pytest
from aafa.features import Features, Feat
from aafa.robust_model import (
    EditModel,
    Runtime,
    checkpoint_features,
    rejoin_loss,
    training_loss,
)
from aafa.voiced_edits import Edit, Unit


def fake(n, d, rng):
    return Feat(
        rng.normal(size=(n, d)).astype("float32"),
        (np.arange(n) + 0.5) * 0.02,
        n * 0.02,
        (0, n * 0.02),
    )


def test_dual_cvec_is_trainable_without_a_mel_side_and_roundtrips(monkeypatch):
    torch.set_num_threads(2)
    model = EditModel("cpu")
    rng = np.random.default_rng(2)
    a, b = fake(14, 768, rng), fake(16, 768, rng)
    rt = Runtime("cpu", model)
    calls = []

    def feature_check(fs, w, kind):
        calls.append(kind)
        assert kind == "cvec"
        return a if len(calls) == 1 else b

    monkeypatch.setattr("aafa.robust_model.feature", feature_check)
    ea = rt.encode(None, False)
    eb = rt.encode(None, True)
    assert calls == ["cvec", "cvec"] and ea.mel is None and eb.mel is None
    segments = [
        ["copy", 0, 100, 0, 100, -1],
        ["voiced_student_only", 100, 100, 100, 140, -1],
        ["copy", 100, 280, 140, 320, -1],
    ]
    lab = {
        "segments_samples": segments,
        "sample_rate": 1000,
        "phone_type_intervals_samples": {
            "teacher": [[1, 0, 100]],
            "student": [[0, 0, 90], [1, 140, 230]],
        },
        "phone_boundary_intervals_samples": {
            "teacher": [[0, 280, True, True]],
            "student": [[0, 320, True, True]],
        },
    }
    model.enable_phone_types(0.1)
    model.enable_phone_boundaries(0.1)
    e = Edit("extra", Unit("test", 100, 160, 100, 160), 100, 100, 40, 1000)
    loss = training_loss(model, a, b, None, [lab], e)
    loss.backward()
    student = model.base.backbone.audio_input_proj
    assert student[-1].in_features == 768 and student[-1].weight.grad.abs().sum() > 0
    assert model.base.proj[-1].weight.grad.abs().sum() > 0
    assert model.phone_type_head.layers[-1].weight.grad.abs().sum() > 0
    assert model.phone_boundary_head.layers[-1].weight.grad.abs().sum() > 0
    assert all(
        not par.requires_grad
        for name, par in model.base.backbone.named_parameters()
        if not name.startswith("audio_input_proj.")
    )
    with torch.no_grad():
        student[-1].bias.add_(0.123)
    stored = model.state()
    assert checkpoint_features(stored) == "dual-cvec"
    other = EditModel("cpu", "dual-cvec")
    other.restore(stored)
    torch.testing.assert_close(
        other.phone_type_logits(a, "teacher"),
        model.phone_type_logits(a, "teacher"), rtol=0, atol=0,
    )
    torch.testing.assert_close(
        other.phone_boundary_logits(a, "teacher"),
        model.phone_boundary_logits(a, "teacher"), rtol=0, atol=0,
    )
    torch.testing.assert_close(
        other(a, b, None)[0], model(a, b, None)[0], rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="does not accept"):
        model(a, b, a)


def test_phone_type_checkpoint_can_start_a_fresh_boundary_head():
    legacy = EditModel("cpu", "dual-cvec")
    legacy.enable_phone_types(0.1)
    state = legacy.state()
    assert "phone_boundaries" not in state

    upgraded = EditModel("cpu", "dual-cvec")
    upgraded.enable_phone_types(0.1)
    upgraded.enable_phone_boundaries(0.1)
    upgraded.restore(state, initialize_phone_boundaries=True)
    assert upgraded.phone_boundary_head is not None
    assert upgraded.phone_boundary_weight == 0.1


def test_restore_can_explicitly_skip_auxiliary_heads():
    checkpoint_model = EditModel("cpu", "dual-cvec")
    checkpoint_model.enable_phone_types(0.1)
    checkpoint_model.enable_phone_boundaries(0.1)
    state = checkpoint_model.state()

    alignment_only = EditModel("cpu", "dual-cvec")
    alignment_only.restore(
        state, load_phone_types=False, load_phone_boundaries=False
    )
    assert alignment_only.phone_type_head is None
    assert alignment_only.phone_boundary_head is None


def test_legacy_is_opt_in_and_v2_warmstart_is_not_resume():
    torch.set_num_threads(2)
    rng = np.random.default_rng(5)
    old = EditModel("cpu", "hybrid")
    small = old.state()
    assert checkpoint_features(small) == "hybrid"
    new = EditModel("cpu")
    new.init_v2(small["base"])
    p = new.base.proj[-1]
    s = new.base.backbone.audio_input_proj[-1]
    torch.testing.assert_close(p.weight, s.weight)
    assert p.weight.data_ptr() != s.weight.data_ptr()
    with pytest.raises(ValueError, match="differ"):
        new.restore(small)
    with pytest.raises(ValueError, match="require"):
        old(fake(10, 768, rng), fake(10, 768, rng))


def test_legacy_mel_matches_overshoot_without_print_or_clipping(capsys):
    import librosa
    import torch.nn.functional as F
    from aafa.fixed_mel import FixedLegacyMel

    torch.set_num_threads(2)
    w = torch.linspace(-1.16, 1.12, 4800)[None]
    mel = FixedLegacyMel()
    extra = mel.win_size - mel.hop_length
    padded = F.pad(w, (extra // 2, (extra + 1) // 2), mode="reflect")
    magnitude = torch.stft(
        padded, mel.n_fft, hop_length=mel.hop_length, win_length=mel.win_size,
        window=mel.window, center=False, normalized=False, onesided=True,
        return_complex=True,
    ).abs()
    basis = torch.from_numpy(librosa.filters.mel(
        sr=48000, n_fft=2048, n_mels=80, fmin=0, fmax=8000,
    )).float()
    ref = torch.log(torch.clamp(basis @ magnitude, min=1e-5))
    fs = Features("cpu", cache=False)
    x, _ = fs.extract(w[0].numpy(), "mel")
    np.testing.assert_array_equal(x, ref[0].T.numpy())
    assert isinstance(fs.mel, FixedLegacyMel)
    assert not capsys.readouterr().out


def test_rejoin_rewards_correct_suffix_not_muting_or_matching_insert():
    sr = 1000
    t = (np.arange(16) + 0.5) * 0.02
    b = (np.arange(19) + 0.5) * 0.02
    segs = [
        ["copy", 0, 100, 0, 100, -1],
        ["extra", 100, 100, 100, 160, -1],
        ["copy", 100, 320, 160, 380, -1],
    ]
    e = Edit("extra", Unit("v", 100, 200, 100, 200), 100, 100, 60, sr)
    lab = {"segments_samples": segs, "sample_rate": sr}
    z = torch.zeros((16, 19), requires_grad=True)
    heads = (torch.zeros(16, requires_grad=True), torch.zeros(19, requires_grad=True))
    loss = rejoin_loss(z, heads, t, b, lab, e)
    loss.backward()
    assert z.grad[:5].count_nonzero() == 0 and z.grad[5, 8] < 0 and z.grad[5, 5] > 0
    assert heads[0].grad[5] < 0 and heads[1].grad[8] < 0
    assert rejoin_loss(z, heads, t, b, lab, None).item() == 0
