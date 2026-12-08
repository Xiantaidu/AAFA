import numpy as np
import pytest
import torch
import sys
from types import ModuleType
from unittest.mock import patch
from aafa.synthetic_data import BASE, POOL, SEED, schedule
from aafa.dataset import records
from aafa.input_pipeline import audio_stream
from aafa.robust_cli import edit_schedule
from aafa.paired_model import supervision_loss


def test_parallel_audio_is_identical_in_order_and_after_resume():
    if not (BASE / POOL).exists():
        pytest.skip("training pool required")
    rows = schedule(list(records(BASE / POOL)), smoke=True)[:8]
    planned = edit_schedule(rows, SEED, 0)
    with audio_stream(rows, planned, 0, SEED, workers=0) as stream:
        serial = list(stream)
    for start in (0, 3):
        with audio_stream(rows, planned, 0, SEED, start=start, workers=2) as stream:
            parallel = list(stream)
        for expected, actual in zip(serial[start:], parallel, strict=True):
            assert expected[:2] == actual[:2]
            x, y = expected[2], actual[2]
            np.testing.assert_array_equal(x[0], y[0])
            assert x[1:] == y[1:]


def test_worker_exception_propagates_and_does_not_skip(monkeypatch):
    import aafa.input_pipeline as pipeline

    rows = [{"id": str(i)} for i in range(5)]

    def fail(row, *args):
        if row["id"] == "2":
            raise ValueError("bad input")
        return row["id"]

    monkeypatch.setattr(pipeline, "prepare_audio", fail)
    librosa = ModuleType("librosa")
    effects = ModuleType("librosa.effects")
    effects.pitch_shift = lambda *args, **kwargs: None
    librosa.effects = effects
    with patch.dict(sys.modules, {"librosa": librosa, "librosa.effects": effects}):
        with pipeline.audio_stream(rows, {}, 0, 1, workers=2) as stream:
            assert next(stream)[2] == "0"
            assert next(stream)[2] == "1"
            with pytest.raises(ValueError, match="bad input"):
                next(stream)


def test_metric_sync_removal_keeps_exact_loss_and_gradient():
    lab = {
        "sample_rate": 1000,
        "segments_samples": [
            ["copy", 0, 100, 0, 100, -1],
            ["missing", 100, 140, 100, 100, -1],
            ["copy", 140, 300, 100, 260, -1],
        ],
    }
    a = np.arange(0.01, 0.3, 0.02)
    b = np.arange(0.01, 0.26, 0.02)
    torch.manual_seed(99)
    u = [
        torch.randn(s, requires_grad=True)
        for s in ((len(a), len(b)), (len(a),), (len(b),))
    ]
    v = [x.detach().clone().requires_grad_() for x in u]
    reference, m = supervision_loss(u, a, b, lab)
    r, n = supervision_loss(v, a, b, lab, collect_metrics=False)
    assert n == {} and "timing" in m
    torch.testing.assert_close(reference, r, rtol=0, atol=0)
    reference.backward()
    r.backward()
    for x, y in zip(u, v):
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)


def test_prefix_feature_retains_hidden_state_index_on_tiny_hubert(monkeypatch):
    # The installed Hubert implementation must produce the same intermediate state
    # when the later layers are removed. Independent of bundled large checkpoint.
    from transformers import HubertConfig, HubertModel

    cfg = HubertConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        conv_dim=(16, 16, 16),
        conv_stride=(5, 2, 2),
        conv_kernel=(10, 3, 3),
        num_conv_pos_embedding_groups=4,
        num_conv_pos_embeddings=16,
        apply_spec_augment=False,
    )
    torch.manual_seed(17)
    net = HubertModel(cfg).eval()
    x = torch.randn(1, 1600)
    with torch.no_grad():
        reference = net(x, output_hidden_states=True).hidden_states[2]
        net.encoder.layers = net.encoder.layers[:2]
        short = net(x, output_hidden_states=False).last_hidden_state
    torch.testing.assert_close(reference, short, rtol=0, atol=0)
