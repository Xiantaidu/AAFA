from types import SimpleNamespace
import numpy as np

from aafa.game_guided import continuous_regions, match_note_groups


def notes(edges, present=None):
    return [{'start': a, 'end': b, 'note_present': True if present is None else present[i]}
            for i, (a, b) in enumerate(zip(edges, edges[1:]))]


def axis(times, source, accepted=None):
    return SimpleNamespace(t=np.asarray(times), source=np.asarray(source),
                           status=np.ones(len(times), np.uint8) if accepted is None else np.asarray(accepted),
                           evidence=np.full(len(times), 0.8))


def test_paired_sustain_includes_weak_interior_and_has_no_internal_fade_region():
    t = np.arange(0.01, 1, 0.02)
    keep = ~((t > 0.3) & (t < 0.7))
    a = axis(t, np.where(keep, t * 0.8, np.nan), keep.astype(int))
    u = np.arange(0.01, 0.8, 0.02)
    good = ~((u > 0.24) & (u < 0.56))
    b = axis(u, np.where(good, u / 0.8, np.nan), good.astype(int))
    pairs = match_note_groups(notes([0, 1]), notes([0, 0.8]), a, b)
    regions = continuous_regions(pairs)
    assert len(regions) == 1
    assert regions[0]['teacher_anchors'] == [0, 1]
    assert regions[0]['student_anchors'] == [0, 0.8]


def test_game_split_and_false_unvoiced_tail_can_pair_as_one_group():
    t = np.arange(0.01, 1, 0.02)
    pairs = match_note_groups(notes([0, 0.8, 1], [True, False]), notes([0, 1]),
                              axis(t, t), axis(t, t))
    assert len(pairs) == 1
    assert pairs[0]['teacher_note_count'] == 2
    assert pairs[0]['student_note_count'] == 1
    assert pairs[0]['teacher_end'] == 1


def test_true_missing_note_remains_a_barrier():
    t = np.arange(0.01, 3, 0.02)
    valid = (t < 1) | (t >= 2)
    source = np.where(t < 1, t, t - 1)
    a = axis(t, np.where(valid, source, np.nan), valid.astype(int))
    u = np.arange(0.01, 2, 0.02)
    b = axis(u, np.where(u < 1, u, u + 1))
    pairs = match_note_groups(notes([0, 1, 2, 3]), notes([0, 1, 2]), a, b)
    regions = continuous_regions(pairs)
    assert len(regions) == 2
    assert regions[0]['teacher_end'] == 1
    assert regions[1]['teacher_start'] == 2


def test_adjacent_matched_notes_share_one_envelope_island():
    t = np.arange(0.01, 2, 0.02)
    pairs = match_note_groups(notes([0, 1, 2]), notes([0, 1, 2]), axis(t, t), axis(t, t))
    region, = continuous_regions(pairs)
    assert region['teacher_anchors'] == [0, 1, 2]
    assert len(region['game_note_groups']) == 2


def test_pitch_identity_alone_cannot_create_a_match():
    t = np.arange(0.01, 1, 0.02)
    uncertain = axis(t, t, np.full(len(t), 2))
    assert match_note_groups(notes([0, 1]), notes([0, 1]), uncertain, uncertain) == []
