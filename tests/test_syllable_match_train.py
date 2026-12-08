import torch

from aafa.features import SR
from aafa.syllable_match_train import episode_loss, evaluate


def logits(preferred, columns):
    result = torch.full((len(preferred), columns), -12.0)
    result[torch.arange(len(preferred)), preferred] = 12.0
    return result


class FixedMatcher:
    def __init__(self, *, miss_next_in_student_role=False):
        self.miss_next_in_student_role = miss_next_in_student_role

    def __call__(self, teacher, student):
        full = logits([0, 3, 1, 2], 4)
        shortened = logits([0, 2, 3], 5)
        if len(teacher) == 4:
            return full, shortened
        if self.miss_next_in_student_role:
            full = logits([0, 3, 3, 2], 4)
        return shortened, full


def test_omitted_target_is_on_the_full_recording_after_swapping_roles():
    full = torch.zeros(4, 3, 1)
    shortened = torch.zeros(3, 3, 1)
    indices = [0, 2, 3]
    matcher = FixedMatcher()
    assert episode_loss(matcher, (full, shortened), indices).item() < 1e-5
    assert episode_loss(matcher, (shortened, full), indices, swapped_roles=True).item() < 1e-5


def test_validation_counts_both_unmatched_directions_and_next_syllable():
    full = torch.zeros(4, 3, 1)
    shortened = torch.zeros(3, 3, 1)
    spans = [(0, SR), (SR, 2 * SR), (2 * SR, 3 * SR), (3 * SR, 4 * SR)]
    shortened_spans = [(0, SR), (SR, int(1.5 * SR)), (int(1.5 * SR), int(2.5 * SR))]
    validation = [
        ((full, shortened), (spans, shortened_spans), [0, 2, 3], 1, False),
        ((shortened, full), (spans, shortened_spans), [0, 2, 3], 1, True),
    ]
    correct = evaluate(FixedMatcher(), validation)
    wrong = evaluate(FixedMatcher(miss_next_in_student_role=True), validation)

    assert correct["selection_score"] == 1.0
    assert wrong["unmatched_teacher_query"] == wrong["unmatched_student_query"] == 1.0
    assert wrong["after_omission"] == .5
    assert wrong["long_mismatched_duration"] == .75
    assert wrong["selection_score"] < correct["selection_score"]


def test_rejoin_loss_penalizes_false_unmatched_after_omission_in_swapped_roles():
    shortened = torch.zeros(3, 3, 1)
    full = torch.zeros(4, 3, 1)
    pair = (shortened, full)
    indices = [0, 2, 3]
    wrong = FixedMatcher(miss_next_in_student_role=True)
    base = episode_loss(wrong, pair, indices, swapped_roles=True, omitted=1)
    rejoin = episode_loss(wrong, pair, indices, swapped_roles=True, omitted=1, rejoin_weight=.25)
    assert rejoin - base > 2.9
