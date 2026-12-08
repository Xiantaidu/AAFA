from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from aafa.alignment_challenge import make_case, anchors, assert_disjoint, timing_knots, error_summary
from aafa.context_boundary_experiment import (
    add_mapping, blank_group, initialize_heads, train_pair, export_model, summarize_group,
)
from aafa.robust_model import EditModel


@pytest.fixture
def audio_row(tmp_path):
    rate = 48000
    wave = np.linspace(-.1, .1, rate * 2, dtype=np.float32)
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(a, wave, rate, subtype="FLOAT")
    sf.write(b, wave, rate, subtype="FLOAT")
    return {"id": "test", "song_key": "held-out", "sample_rate": rate,
            "a_feature_path": str(a), "b_feature_path": str(b),
            "a_duration_s": 2., "b_duration_s": 2.,
            "phones_samples": [["a", 0, 24000, 0, 24000],
                               ["i", 24000, 48000, 24000, 48000],
                               ["u", 48000, 72000, 48000, 72000],
                               ["o", 72000, 96000, 72000, 96000]]}


def test_shift_and_warp_change_waveform_and_truth_together(audio_row, tmp_path):
    shift = make_case(audio_row, "shift", "test", tmp_path, Path)
    assert shift["b_duration"] == pytest.approx(2.37)
    np.testing.assert_allclose(anchors(shift)[:, 1] - anchors(shift)[:, 0], .37)
    wave, _ = sf.read(shift["b_path"])
    assert np.all(wave[:17760] == 0.)
    group = blank_group()
    add_mapping(group, shift)
    metric = summarize_group(group)["mapping"]
    assert metric["hit50"] == 0.
    warped = make_case(audio_row, "warp", "test", tmp_path, Path)
    x, y = timing_knots(96000, warped["id"])
    expected = np.interp(anchors(warped)[:, 0] * 48000, x, y) / 48000
    np.testing.assert_allclose(anchors(warped)[:, 1], expected)
    assert len(sf.read(warped["b_path"])[0]) == int(y[-1])


def test_insert_delete_preserve_endpoint_ownership_and_mark_nonmatches(audio_row, tmp_path):
    inserted = make_case(audio_row, "insert", "test", tmp_path, Path,
                         distractor=audio_row["a_feature_path"])
    left = inserted["transform"]["at_sample"] / 48000
    extra = inserted["transform"]["inserted_samples"] / 48000
    prior = next(p for p in inserted["phones_b"] if p[2] == left)
    following = next(p for p in inserted["phones_b"] if p[1] == left+extra)
    assert prior[2] == left and following[1] == pytest.approx(left+.6)
    assert inserted["reject_b"] == [[left, left+extra]]
    deleted = make_case(audio_row, "delete", "test", tmp_path, Path)
    assert len(deleted["phones_b"]) == 3 and len(deleted["matches"]) == 3
    assert len(deleted["reject_a"]) == 1
    assert deleted["b_duration"] == pytest.approx(1.5)


def test_challenge_rejects_source_leakage(audio_row):
    with pytest.raises(ValueError, match="songs"):
        assert_disjoint([audio_row], [audio_row], Path)
    with pytest.raises(ValueError, match="paths"):
        assert_disjoint([audio_row], [{**audio_row, "song_key": "other"}], Path)


def test_error_thresholds_are_inclusive_despite_float_roundoff(audio_row, tmp_path):
    summary = error_summary([20.000000000000018, 30.00000000000003, 50.0000000000001, np.nan])
    assert summary["hit20"] == .25 and summary["hit30"] == .5 and summary["hit50"] == .75
    case = make_case(audio_row, "clean", "test", tmp_path, Path)
    group = blank_group()
    add_mapping(group, case)
    assert summarize_group(group)["mapping"]["hit50"] == 1.


def feats(seed):
    return SimpleNamespace(x=np.random.default_rng(seed).normal(size=(20, 768)).astype("float32"),
                           t=np.arange(.01, .4, .02))


def test_context_uses_other_audio_and_legacy_outputs_are_identical():
    torch.set_num_threads(2)
    model = EditModel("cpu")
    a, b, c = feats(1), feats(2), feats(3)
    raw_a, raw_b = model.base.contextual_frames(a, b)
    norm_a, norm_b = model.base.frame_embeddings(a, b)
    torch.testing.assert_close(torch.nn.functional.normalize(raw_a, dim=-1), norm_a, rtol=0, atol=0)
    torch.testing.assert_close(torch.nn.functional.normalize(raw_b, dim=-1), norm_b, rtol=0, atol=0)
    model.enable_phone_boundaries(.1, source="backbone")
    ab = model.phone_boundary_pair_logits(a, b)[0]
    ac = model.phone_boundary_pair_logits(a, c)[0]
    assert not torch.allclose(ab, ac)
    with pytest.raises(ValueError, match="both audio"):
        model.phone_boundary_logits(a, "teacher")
    restored = EditModel("cpu")
    restored.restore(model.state())
    assert restored.phone_boundary_source == "backbone"
    torch.testing.assert_close(restored.phone_boundary_pair_logits(a, b)[0], ab, rtol=0, atol=0)


def test_controlled_step_freezes_all_backbone_parameters_and_resumes_exactly():
    torch.set_num_threads(2)
    model = EditModel("cpu").eval().requires_grad_(False)
    model.enable_phone_boundaries(.1)
    model.requires_grad_(False)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    heads = initialize_heads(model, 7)
    for key in heads["projection"].state_dict():
        torch.testing.assert_close(heads["projection"].state_dict()[key],
                                   heads["backbone"].state_dict()[key], rtol=0, atol=0)
    opts = {key: torch.optim.AdamW(head.parameters(), lr=1e-4) for key, head in heads.items()}
    runtime = SimpleNamespace(model=model, teacher=lambda ref: feats(1 if str(ref["path"]) == "a" else 2))
    case = {"id": "x", "a_path": "a", "b_path": "b",
            "phones_a": [["a", 0., .2], ["i", .2, .4]],
            "phones_b": [["a", 0., .16], ["i", .16, .4]]}
    assert all(np.isfinite(value) for value in train_pair(runtime, case, heads, opts).values())
    for key, value in model.named_parameters():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    saved_heads = {key: deepcopy(head.state_dict()) for key, head in heads.items()}
    saved_opts = {key: deepcopy(opt.state_dict()) for key, opt in opts.items()}
    train_pair(runtime, case, heads, opts)
    restored_heads = initialize_heads(model, 55)
    restored_opts = {key: torch.optim.AdamW(head.parameters(), lr=1e-4)
                     for key, head in restored_heads.items()}
    for key in heads:
        restored_heads[key].load_state_dict(saved_heads[key])
        restored_opts[key].load_state_dict(saved_opts[key])
    train_pair(runtime, case, restored_heads, restored_opts)
    for source in heads:
        for key, value in heads[source].state_dict().items():
            torch.testing.assert_close(value, restored_heads[source].state_dict()[key], rtol=0, atol=0)
    exported = export_model(model, heads["backbone"], "backbone")
    restored = EditModel("cpu")
    restored.restore(exported)
    torch.testing.assert_close(restored.phone_boundary_pair_logits(feats(1), feats(2))[0],
                               heads["backbone"](model.base.contextual_frames(feats(1), feats(2))[0]),
                               rtol=0, atol=0)
