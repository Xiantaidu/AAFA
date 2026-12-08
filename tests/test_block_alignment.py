import numpy as np
import pytest

from aafa.block_alignment import (BlockSettings, segment_blocks, match_blocks,
                                   refine_anchors, continuous_regions)


def blocks(edges):
    return [dict(start=a, end=b, start_confidence=.9, end_confidence=.9) for a, b in zip(edges, edges[1:])]


def feature_sequence(ids, durations=None):
    durations = durations or [1.] * len(ids)
    edges = np.r_[0., np.cumsum(durations)]
    t = np.arange(.01, edges[-1], .02)
    x = np.eye(8)[np.asarray(ids)[np.searchsorted(edges[1:], t)]]
    return x.astype(np.float32), t, blocks(edges)


def test_independent_segmentation_does_not_fill_silence_between_phonemes():
    t = np.arange(.01, 1.6, .02)
    probs = np.zeros((len(t), 2))
    for at, channel in ((.11, 0), (.49, 1), (.91, 0), (1.29, 1)):
        probs[np.argmin(abs(t - at)), channel] = .95
    energy = np.zeros(len(t))
    energy[((t >= .1) & (t < .5)) | ((t >= .9) & (t < 1.3))] = 1.
    result = segment_blocks(t, probs, energy, 1.6)
    assert len(result) == 2
    assert all(not (b['start'] < .7 < b['end']) for b in result)
    assert segment_blocks(t, probs, energy * 0, 1.6) == []


def test_repeated_blocks_keep_position_and_missing_block_is_skipped():
    a = feature_sequence([0, 1, 0, 2, 3])
    b = feature_sequence([0, 1, 0, 3])
    pairs, _ = match_blocks(*a, *b, BlockSettings(maximum_group=1))
    assert [(p['teacher_indices'][0], p['student_indices'][0]) for p in pairs] == [(0, 0), (1, 1), (2, 2), (4, 3)]


def test_oversegmented_sustain_can_merge_without_matching_previous_audio():
    a = feature_sequence([0, 1, 2])
    b = feature_sequence([0, 1, 1, 2], [1., .5, .5, 1.])
    pairs, _ = match_blocks(*a, *b)
    assert any(p['teacher_indices'] == [1, 2] and p['student_indices'] == [1, 3] for p in pairs)


def test_inserted_unrelated_block_remains_unmatched():
    a = feature_sequence([0, 1, 2])
    b = feature_sequence([0, 7, 1, 2])
    pairs, _ = match_blocks(*a, *b, BlockSettings(maximum_group=1))
    used = [i for p in pairs for i in range(*p['student_indices'])]
    assert used == [0, 2, 3]


def test_refinement_retains_endpoints_and_bounded_strict_monotonicity():
    a = np.arange(.01, 1., .02)
    b = np.arange(.01, .8, .02)
    z = 3 - 40 * abs(a[:, None] * .8 - b[None, :])
    at, bt, support, quality = refine_anchors(z, a, b, [0, 1, 0, .8])
    assert (at[0], at[-1], bt[0], bt[-1]) == (0, 1, 0, .8)
    slopes = np.diff(bt) / np.diff(at)
    assert np.all((slopes >= .25 - 1e-7) & (slopes <= 4 + 1e-7))
    assert support > .9 and quality > .8


def test_adjacent_matches_share_one_render_region_but_omissions_do_not():
    def pair(a, b):
        return dict(teacher_indices=[a, a + 1], student_indices=[b, b + 1],
                    teacher_anchors=[float(a), float(a + 1)], student_anchors=[float(b), float(b + 1)],
                    accepted=True, quality=.8)
    regions = continuous_regions([pair(0, 0), pair(1, 1), pair(3, 2)])
    assert len(regions) == 2
    assert regions[0]['teacher_anchors'] == [0., 1., 2.]
    assert regions[1]['teacher_start'] == 3.


def test_invalid_boundaries_and_stretch_are_rejected():
    with pytest.raises(ValueError):
        segment_blocks(np.array([.1, .1]), np.zeros((2, 2)), np.ones(2), 1.)
    with pytest.raises(ValueError):
        BlockSettings(maximum_group=20).validate()
    with pytest.raises(ValueError):
        refine_anchors(np.ones((2, 2)), np.array([.1, .2]), np.array([.1, .2]), [0, 1, 0, 5])
