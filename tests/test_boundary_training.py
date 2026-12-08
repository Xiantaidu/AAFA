from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest
import torch

from aafa.boundary_training import (
    boundary_training_examples, boundary_training_step, freeze_for_boundary_training,
)
from aafa.phone_types import BOUNDARY_TARGET_VERSION, LEGACY_BOUNDARY_TARGET_VERSION
from aafa.real_pair_finetune import resume_config_matches, save_best_boundary
from aafa.robust_model import EditModel


def feature():
    return SimpleNamespace(
        t=np.arange(.01, .8, .02),
        x=np.random.default_rng(17).normal(size=(40, 768)).astype(np.float32),
    )


@pytest.mark.parametrize("architecture", ["conv3", "residual"])
def test_boundary_step_and_checkpoint_preserve_alignment_and_type_weights(architecture):
    torch.set_num_threads(2)
    model = EditModel("cpu")
    model.enable_phone_types(.1)
    model.enable_phone_boundaries(.1, architecture)
    before = deepcopy(model.state())
    parameters = freeze_for_boundary_training(model)
    optimizer = torch.optim.AdamW(parameters, lr=1e-3)
    rt = SimpleNamespace(model=model, teacher=lambda ref: feature())
    loss = boundary_training_step(rt, {
        "reference": {"path": "training.wav"}, "start": 0., "core": (0., .8),
        "intervals": [[0., .2], [.2, .5], [.5, .8]],
    }, optimizer, parameters)
    assert np.isfinite(loss) and loss > 0
    assert all(p.requires_grad == name.startswith("phone_boundary_head.")
               for name, p in model.named_parameters())
    after = model.state()
    for group in ("base", "student_projection", "phone_types"):
        left, right = before[group], after[group]
        if group == "base":
            left, right = left["trainable"], right["trainable"]
        elif group == "phone_types":
            left, right = left["state_dict"], right["state_dict"]
        for name in left:
            torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
    torch.testing.assert_close(before["offset"], after["offset"], rtol=0, atol=0)
    assert any(not torch.equal(value, after["phone_boundaries"]["state_dict"][name])
               for name, value in before["phone_boundaries"]["state_dict"].items())
    restored = EditModel("cpu")
    restored.restore(after)
    assert restored.phone_boundary_head.architecture == architecture
    assert restored.phone_boundary_target_version == BOUNDARY_TARGET_VERSION
    for role in ("teacher", "student"):
        torch.testing.assert_close(restored.phone_boundary_logits(feature(), role),
                                   model.phone_boundary_logits(feature(), role), rtol=0, atol=0)


def test_old_boundary_checkpoint_loads_without_metadata_and_rejects_structure_mismatch():
    model = EditModel("cpu")
    model.enable_phone_boundaries(.1)
    state = deepcopy(model.state())
    state["phone_boundaries"].pop("architecture")
    state["phone_boundaries"].pop("target_version")
    other = EditModel("cpu")
    other.restore(state)
    assert other.phone_boundary_target_version == LEGACY_BOUNDARY_TARGET_VERSION
    residual = EditModel("cpu")
    residual.enable_phone_boundaries(.1, "residual")
    with pytest.raises(ValueError, match="architecture differs"):
        residual.restore(state)
    state.pop("phone_boundaries")
    residual.restore(state, initialize_phone_boundaries=True)
    assert residual.phone_boundary_head.architecture == "residual"


def test_unique_recording_windows_union_partial_annotations_without_clipping_edges():
    row = {"a_feature_path": "a.wav", "b_feature_path": "b.wav",
           "a_duration_s": 14., "b_duration_s": 14., "sample_rate": 1000,
           "phones_samples": [["a", 0, 10000, 0, 10000]]}
    extra = {**row, "phones_samples": [["i", 10000, 14000, 10000, 14000]]}
    examples = boundary_training_examples([row, row, extra], "zh", Path,
                                         window_seconds=10., window_step_seconds=8.)
    assert len(examples) == 4
    for example in examples:
        assert example["intervals"] == [(0., 10.), (10., 14.)]
    assert examples[0]["core"] == (0., 9.)
    assert examples[1]["core"] == (9., 14.)
    assert examples[1]["reference"]["crop"] == (8., 14.)
    with pytest.raises(ValueError, match="Inconsistent"):
        boundary_training_examples([row, {**row, "a_duration_s": 13.}], "zh", Path,
                                   window_seconds=10., window_step_seconds=8.)


def test_resume_cannot_silently_change_target_rules_or_training_mode():
    old = {"phone_boundary_supervision": {"weight": .1}}
    explicit_legacy = {"phone_boundary_supervision": {
        "weight": .1, "architecture": "conv3", "target_version": LEGACY_BOUNDARY_TARGET_VERSION,
    }}
    assert resume_config_matches(old, explicit_legacy)
    new = deepcopy(explicit_legacy)
    new["phone_boundary_supervision"]["target_version"] = BOUNDARY_TARGET_VERSION
    assert not resume_config_matches(old, new)
    assert not resume_config_matches(new, {**new, "boundary_training": {"learning_rate": 1e-4}})


def test_boundary_best_uses_micro_counts_and_survives_worse_epochs(tmp_path):
    model = SimpleNamespace(state=lambda: {"weight": torch.tensor(1.)})

    def report(epoch, tp):
        return {"epoch": epoch, "step": epoch * 2, "phone_boundary_validation": {
            "threshold": .5,
            **{edge: {"true_positive": tp, "false_positive": 10-tp,
                      "false_negative": 10-tp, "tolerance_ms": 30.}
               for edge in ("onset", "offset")},
        }}

    first = report(1, 7)
    best = save_best_boundary(tmp_path, model, first, {}, None)
    assert best == pytest.approx(.7)
    assert first["phone_boundary_validation"]["combined"]["reference_events"] == 20
    best = save_best_boundary(tmp_path, model, report(2, 5), {}, best)
    assert best == pytest.approx(.7)
    saved = torch.load(tmp_path / "best_boundary.pt", weights_only=True)
    assert saved["epoch"] == 1
    assert saved["boundary_checkpoint_selection"]["tolerance_ms"] == 30.


def test_boundary_cli_trains_resumes_and_keeps_independent_best(tmp_path, monkeypatch):
    from aafa import real_pair_finetune as trainer

    class TinyAdapter(torch.nn.Module):
        def __init__(self, device):
            super().__init__()
            self.proj = torch.nn.Sequential(torch.nn.LayerNorm(768), torch.nn.Linear(768, 8))
            self.backbone = torch.nn.Module()

        def small_state(self):
            return {k: v.detach().cpu() for k, v in self.state_dict().items()
                    if not k.startswith("backbone.")}

        def load_small(self, state):
            self.proj.load_state_dict({k.removeprefix("proj."): v
                                      for k, v in state["trainable"].items()})

    monkeypatch.setattr("aafa.robust_model.VocalAdapter", TinyAdapter)
    monkeypatch.setattr(trainer, "Runtime", lambda device, model, **kw: SimpleNamespace(
        model=model, teacher=lambda ref: feature(),
    ))
    monkeypatch.setattr(trainer, "validate", lambda *a, **kw: {
        "song_macro_a_to_b_hit50": .99, "song_macro_a_to_b_coverage": .99,
    })
    monkeypatch.setattr(trainer, "validate_phone_types", lambda *a, **kw: None)
    scores = iter((4, 7, 5, 6))  # initial model, epochs 1, 2, then resumed epoch 3

    def boundary_validation(*args, **kwargs):
        tp = next(scores)
        return {"threshold": .5, **{edge: {
            "true_positive": tp, "false_positive": 10-tp, "false_negative": 10-tp,
            "tolerance_ms": 30., "f1": tp/10,
        } for edge in ("onset", "offset")}}

    monkeypatch.setattr(trainer, "validate_phone_boundaries", boundary_validation)
    monkeypatch.setattr(trainer, "ordered_real_pairs", lambda *a, **kw: pytest.fail(
        "Boundary-only mode must not enter the paired alignment/augmentation loop"
    ))
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "valid"):
        row = {"id": split, "song_key": split, "sample_rate": 1000,
               "a_feature_path": f"{split}_a.wav", "b_feature_path": f"{split}_b.wav",
               "a_duration_s": .8, "b_duration_s": .8,
               "phones_samples": [["a", 0, 200, 0, 200], ["i", 200, 800, 200, 800]]}
        (data / f"{split}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    model = EditModel("cpu")
    model.enable_phone_types(.1)
    model.enable_phone_boundaries(.1)
    initial = tmp_path / "initial.pt"
    torch.save({"model": model.state(), "epoch": 6}, initial)
    run = tmp_path / "run"
    common = ["train_real_pairs.py", "--data", str(data), "--run-dir", str(run),
              "--device", "cpu", "--workers", "0", "--phone-type-language", "zh",
              "--save-every-steps", "1"]
    monkeypatch.setattr(sys, "argv", common + [
        "--init-checkpoint", str(initial), "--boundary-only", "--boundary-learning-rate", ".001",
        "--boundary-head", "residual", "--reset-boundary-head", "--epochs", "2",
    ])
    mid_epoch = []
    original_checkpoint = trainer.checkpoint

    def capture_checkpoint(path, state):
        if path.name == "last.pt" and state["epoch"] == 0 and state["cursor"] == 1:
            mid_epoch.append(deepcopy(state))
        original_checkpoint(path, state)

    monkeypatch.setattr(trainer, "checkpoint", capture_checkpoint)
    trainer.main()
    last = torch.load(run / "last.pt", weights_only=True)
    assert last["epoch"] == 2 and last["cursor"] == 0 and last["step"] == 4
    assert last["config"]["synthetic_replay_per_epoch"] == 0
    assert last["config"]["boundary_training"]["learning_rate"] == .001
    assert last["best_boundary"] == pytest.approx(.7)
    assert len(last["optimizer"]["state"]) == len(last["model"]["phone_boundaries"]["state_dict"])

    # Restart from a checkpoint halfway through an epoch, then compare with
    # uninterrupted training. This catches paired-row vs recording-window cursors
    # and optimizer state accidentally bound to the frozen projection parameters.
    monkeypatch.setattr(trainer, "checkpoint", original_checkpoint)
    resumed_run = tmp_path / "mid_epoch_run"
    resumed_run.mkdir()
    torch.save(mid_epoch[0], resumed_run / "last.pt")
    scores = iter((7, 5))
    resumed_common = [str(resumed_run) if value == str(run) else value for value in common]
    monkeypatch.setattr(sys, "argv", resumed_common + ["--resume", "--epochs", "2"])
    trainer.main()
    from_middle = torch.load(resumed_run / "last.pt", weights_only=True)
    assert from_middle["epoch"] == 2 and from_middle["step"] == 4
    for key, value in last["model"]["phone_boundaries"]["state_dict"].items():
        torch.testing.assert_close(from_middle["model"]["phone_boundaries"]["state_dict"][key],
                                   value, rtol=0, atol=0)

    scores = iter((6,))
    monkeypatch.setattr(sys, "argv", common + ["--resume", "--epochs", "3"])
    trainer.main()
    resumed = torch.load(run / "last.pt", weights_only=True)
    assert resumed["epoch"] == 3 and resumed["step"] == 6
    assert resumed["best_boundary"] == pytest.approx(.7)
    assert resumed["model"]["phone_boundaries"]["architecture"] == "residual"
    assert resumed["optimizer"]["param_groups"][0]["lr"] == .001
    assert torch.load(run / "best_boundary.pt", weights_only=True)["epoch"] == 1
    for key, value in model.state()["base"]["trainable"].items():
        torch.testing.assert_close(resumed["model"]["base"]["trainable"][key], value, rtol=0, atol=0)
