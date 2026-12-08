import numpy as np
import pytest
import torch
from types import SimpleNamespace

from aafa.phone_types import (
    LEGACY_BOUNDARY_TARGET_VERSION,
    IGNORE,
    boundary_pair_prior,
    classification_loss,
    confusion_report,
    frame_targets,
    is_boundary_phone,
    phone_boundary_indices,
    phone_boundary_intervals_from_phones,
    phone_boundary_intervals_from_segments,
    phone_boundary_loss,
    phone_boundary_targets,
    phone_type,
    phone_type_intervals_from_phones,
    segment_phone_types,
    transformed_phone_intervals,
)
from aafa.paired_model import supervision_loss
from aafa.robust_model import training_loss


def test_adjacent_phone_edges_peak_at_the_same_true_boundary_on_both_sides():
    times = np.array([.08, .10, .12])
    targets = phone_boundary_targets(times, [[0, 100], [100, 200]], 1000)
    np.testing.assert_allclose(targets[1], [1., 1.])
    np.testing.assert_allclose(targets[[0, 2]], np.full((2, 2), np.exp(-.5)), rtol=1e-6)
    legacy = phone_boundary_targets(
        times, [[0, 100], [100, 200]], 1000, version=LEGACY_BOUNDARY_TARGET_VERSION,
    )
    assert legacy[1, 1] < 1e-4 and legacy[0, 1] > .6


def test_boundary_gaussians_do_not_cross_unknown_gaps_or_invent_crop_edges():
    targets = phone_boundary_targets(
        [.09, .10, .105, .11, .12, .18, .19],
        [[0, 100, None, True], [110, 200, False, None]], 1000,
    )
    assert targets[1, 1] == 1.0  # a real endpoint is annotated too
    assert np.all(targets[2] == IGNORE)
    assert np.all(targets[3:5] == 0.)  # no Gaussian leaks across the gap
    assert np.all(targets[5:, 1] == IGNORE)  # missing edge beyond the crop
    assert np.all(targets[:, 0][targets[:, 0] != IGNORE] == 0.)


def test_phone_inventory_groups_existing_mandarin_and_japanese_labels():
    assert phone_type("ang", "auto") == 0
    assert phone_type("zh/i", "auto") == 0
    assert phone_type("ja/N", "auto") == 1
    assert phone_type("zh/sh", "auto") == 1
    assert phone_type("SP", "auto") == IGNORE
    assert phone_type("AP", "zh") == IGNORE
    assert phone_type("unclassified", "auto") == IGNORE


def test_unknown_phone_frames_and_phone_boundaries_are_ignored():
    targets = frame_targets(
        np.array([0.005, 0.03, 0.07, 0.10, 0.12, 0.15, 0.19, 0.25]),
        [[0, 0, 100], [1, 100, 200]],
        sample_rate=1000,
        margin=0.01,
    )
    np.testing.assert_array_equal(
        targets, [IGNORE, 0, 0, IGNORE, 1, 1, IGNORE, IGNORE]
    )


def test_phone_boundary_targets_only_supervise_annotated_phone_interiors():
    times = np.array([0.01, 0.03, 0.11, 0.21, 0.23, 0.29, 0.31])
    targets = phone_boundary_targets(
        times,
        [[0, 100, True, False], [200, 300, False, True]],
        sample_rate=1000,
    )
    assert targets[0, 0] > 0.8 and targets[0, 1] == 0.0
    assert targets[3, 0] == 0.0 and targets[5, 1] > 0.8
    np.testing.assert_array_equal(targets[2], [IGNORE, IGNORE])
    np.testing.assert_array_equal(targets[6], [IGNORE, IGNORE])

    logits = torch.zeros((len(times), 2), requires_grad=True)
    phone_boundary_loss(logits, targets).backward()
    assert logits.grad[2].count_nonzero() == 0
    assert logits.grad[6].count_nonzero() == 0
    assert logits.grad[[0, 3, 5]].abs().sum() > 0


def test_boundary_pair_prior_rewards_same_edge_probabilities_only():
    teacher = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    student = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    prior = boundary_pair_prior(teacher, student, 0.5)
    np.testing.assert_allclose(prior, [[0.5, 0.0], [0.0, 0.5]])
    with pytest.raises(ValueError, match="weight"):
        boundary_pair_prior(teacher, student, 3.0)


def test_boundary_supervision_accepts_unmapped_phone_symbols_but_ignores_events():
    phones = [
        ["custom_phone", 0, 100, 0, 100],
        ["SP", 100, 150, 100, 150],
        ["zh/a", 150, 250, 150, 250],
        ["<unk>", 250, 300, 250, 300],
    ]
    segments = [
        ["real_phone", 0, 100, 0, 100, 0],
        ["real_phone", 100, 150, 100, 150, 1],
        ["real_phone", 150, 250, 150, 250, 2],
        ["real_phone", 250, 300, 250, 300, 3],
    ]
    eligible = phone_boundary_indices(phones, segments, "zh")
    assert eligible == {0, 2}
    assert is_boundary_phone("custom_phone")
    assert not is_boundary_phone("ja/SP")
    intervals = phone_boundary_intervals_from_segments(segments, eligible)
    assert intervals == {
        "teacher": [[0, 100, True, True], [150, 250, True, True]],
        "student": [[0, 100, True, True], [150, 250, True, True]],
    }
    from_phones = phone_boundary_intervals_from_phones(phones, "zh")
    assert from_phones["teacher"] == intervals["teacher"]


def test_transformed_crop_overlap_keeps_same_class_and_masks_conflict():
    intervals = transformed_phone_intervals(
        [
            ["real_phone", 0, 100, 0, 120, 0],
            ["real_phone", 100, 200, 100, 200, 1],
            ["real_phone", 200, 300, 180, 260, 2],
            ["real_phone", 300, 400, 260, 300, 3],
        ],
        {0: 0, 1: 0, 2: 1, 3: 0},
    )
    assert intervals["student"] == [[0, 0, 180], [1, 200, 260], [0, 260, 300]]
    targets = frame_targets(
        (np.arange(15) + 0.5) * 0.02, intervals["student"], 1000
    )
    assert targets[9] == IGNORE


def test_type_intervals_follow_final_augmented_segments_and_ignore_unknown():
    phones = [
        ["zh/a", 0, 100, 0, 100],
        ["zh/b", 100, 200, 100, 200],
        ["SP", 200, 250, 200, 250],
    ]
    segments = [
        ["real_phone", 0, 100, 0, 100, 0],
        ["real_phone", 100, 200, 100, 200, 1],
        ["unknown_gap", 200, 250, 200, 250, -2],
    ]
    labels = segment_phone_types(phones, segments, "auto")
    assert labels == {0: 0, 1: 1}

    # Simulate a crop and prefixed hard negative after type labels were derived.
    cropped_and_shifted = [
        ["real_phone", 0, 100, 20, 120, 0],
        ["real_phone", 100, 200, 120, 220, 1],
        ["unknown_gap", 200, 250, 220, 270, -2],
    ]
    result = transformed_phone_intervals(cropped_and_shifted, labels)
    assert result == {
        "teacher": [[0, 0, 100], [1, 100, 200]],
        "student": [[0, 20, 120], [1, 120, 220]],
    }


def test_boundary_targets_follow_independent_warped_crops_and_student_prefix():
    segments = [
        ["real_phone", 0, 100, 0, 200, 0],
        ["unknown_gap", 100, 130, 200, 250, -2],
        ["real_phone", 130, 300, 250, 450, 1],
    ]
    intervals = phone_boundary_intervals_from_segments(
        segments, {0, 1}, teacher_crop=(50, 220), student_crop=(205, 450), student_prefix=80,
    )
    assert intervals == {
        "teacher": [[0, 50, None, True], [80, 170, True, None]],
        "student": [[125, 325, True, True]],
    }
    target = phone_boundary_targets([.001, .049, .06, .081, .169], intervals["teacher"], 1000)
    assert target[0, 0] == target[-1, 1] == IGNORE
    assert target[1, 1] > .99 and target[3, 0] > .99
    assert np.all(target[2] == IGNORE)
    student = phone_boundary_targets([.02, .10, .126, .324], intervals["student"], 1000)
    assert np.all(student[:2] == IGNORE)
    assert student[2, 0] > .99 and student[3, 1] > .99


def test_hard_negative_max_excludes_unknown_candidates_in_both_directions():
    times = np.array([.01, .03, .05])
    feat = SimpleNamespace(t=times)
    z = torch.zeros((3, 3))
    z[0, 2] = z[2, 0] = 4.
    z.requires_grad_()

    class Model:
        offset = torch.zeros(1)
        phone_type_head = phone_boundary_head = None

        def __call__(self, *args):
            return z, (torch.zeros(3), torch.zeros(3)), torch.zeros_like(z)

    labels = {"sample_rate": 1000, "segments_samples": [
        ["unknown_gap", 0, 20, 0, 20, -2],
        ["real_phone", 20, 40, 20, 40, 1],
        ["teacher_only", 40, 60, 40, 40, 2],
        ["student_only", 60, 60, 40, 60, 3],
    ]}
    training_loss(Model(), feat, feat, None, [labels]).backward()
    assert torch.all(z.grad[0, :] == 0) and torch.all(z.grad[:, 0] == 0)
    assert z.grad[1, 1] < 0 and z.grad[1, 2] > 0 and z.grad[2, 1] > 0


def test_synthetic_student_edits_shift_only_surviving_phone_targets():
    from aafa.voiced_edits import Edit, Unit

    phones = [
        ["a", 0, 100, 0, 100],
        ["sh", 100, 200, 100, 200],
        ["i", 200, 300, 200, 300],
    ]
    inserted = phone_type_intervals_from_phones(
        phones, "zh", Edit("extra", Unit("x", 100, 100, 100, 100), 100, 100, 40, 1000)
    )
    assert inserted["teacher"] == [[0, 0, 100], [1, 100, 200], [0, 200, 300]]
    assert inserted["student"] == [[0, 0, 100], [1, 140, 240], [0, 240, 340]]

    deleted = phone_type_intervals_from_phones(
        phones, "zh", Edit("missing", Unit("x", 100, 200, 100, 200), 100, 200, 0, 1000)
    )
    assert deleted["student"] == [[0, 0, 100], [0, 100, 200]]


def test_inserted_student_audio_has_no_synthetic_phone_boundary_labels():
    from aafa.voiced_edits import Edit, Unit

    phones = [["zh/a", 0, 200, 0, 200]]
    edit = Edit("extra", Unit("insert", 80, 80, 80, 80), 80, 80, 40, 1000)
    intervals = phone_boundary_intervals_from_phones(phones, "zh", edit)
    assert intervals["teacher"] == [[0, 200, True, True]]
    assert intervals["student"] == [
        [0, 80, True, False],
        [120, 240, False, True],
    ]
    targets = phone_boundary_targets(
        [0.05, 0.09, 0.11, 0.13, 0.20],
        intervals["student"],
        sample_rate=1000,
    )
    np.testing.assert_array_equal(targets[2], [IGNORE, IGNORE])
    assert np.max(np.abs(targets[3])) < 1e-4


def test_unknown_targets_have_no_loss_gradient():
    logits = torch.zeros((6, 2), requires_grad=True)
    targets = np.array([0, 0, IGNORE, IGNORE, 1, 1])
    loss = classification_loss(logits, targets)
    loss.backward()
    assert torch.equal(logits.grad[2:4], torch.zeros_like(logits.grad[2:4]))
    assert logits.grad[0:2].abs().sum() > 0
    assert logits.grad[4:6].abs().sum() > 0

    report = confusion_report(np.tile([0.8, 0.2], (6, 1)), targets)
    assert report["labelled_frames"] == 4
    assert report["ignored_frames"] == 2
    assert report["recall"]["consonant"] == 0.0


def test_classification_rejects_overlapping_boundaries_and_shape_errors():
    with pytest.raises(ValueError, match="Overlapping"):
        frame_targets([0.05, 0.15], [[0, 0, 100], [1, 50, 200]], 1000, margin=0)
    with pytest.raises(ValueError, match="shape"):
        classification_loss(torch.zeros((3, 2)), np.zeros(2, dtype=int))


def test_alignment_support_loss_does_not_turn_unknown_intervals_into_negatives():
    times = np.array([0.05, 0.15, 0.25, 0.35])
    similarity = torch.zeros((4, 4), requires_grad=True)
    teacher_support = torch.zeros(4, requires_grad=True)
    student_support = torch.zeros(4, requires_grad=True)
    labels = {
        "sample_rate": 1000,
        "segments_samples": [
            ["real_phone", 0, 200, 0, 200, 0],
            ["unknown_gap", 200, 400, 200, 400, -2],
        ],
    }
    loss, _ = supervision_loss(
        (similarity, teacher_support, student_support), times, times, labels,
        collect_metrics=False,
    )
    loss.backward()
    assert teacher_support.grad[2:].count_nonzero() == 0
    assert student_support.grad[2:].count_nonzero() == 0
