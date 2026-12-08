import numpy as np
import pytest

from aafa.duration_decode import (
    DurationCosts,
    _match_evidence,
    _duration_lattice,
    _rate_transform,
    _segment_score,
    decode_duration,
    rate_steps,
)


def test_rate_transform_matches_all_predecessors():
    rng = np.random.default_rng(7)
    logs = np.log(rate_steps()[:, 1] / rate_steps()[:, 0])
    values = rng.normal(size=len(logs)).astype(np.float32)
    expected = np.max(values[:, None] - 1.3 * np.abs(logs[:, None] - logs[None, :]), axis=0)
    np.testing.assert_allclose(_rate_transform(values, logs, 1.3), expected, atol=1e-6)


@pytest.mark.parametrize("use_support", [False, True])
@pytest.mark.parametrize("duration_prior", [0.0, 2.0])
@pytest.mark.parametrize("outlier", [0.0, 0.3])
def test_duration_lattice_matches_exhaustive_paths_and_marginals(use_support, duration_prior, outlier):
    z = np.asarray([[1.4, -2.1, 2.2], [-1.0, 0.8, -0.4]], dtype=np.float32)
    steps = rate_steps()
    costs = DurationCosts(support=0.5 if use_support else 0.0, gap_duration=duration_prior,
                          outlier_probability=outlier)
    likelihood = (np.logaddexp(np.log1p(-outlier) + z, np.log(outlier))
                  if outlier else z)
    count = len(steps)
    logs = np.log(steps[:, 1] / steps[:, 0])
    scores = []
    expected_via = np.full(z.shape, -1e20)
    ah = np.asarray([1.2, -0.8], dtype=np.float32) if use_support else None
    bh = np.asarray([-0.2, 1.6, 0.4], dtype=np.float32) if use_support else None
    teacher_gap = costs.support * ah if use_support else np.zeros(2)
    student_gap = costs.support * bh if use_support else np.zeros(3)
    boundaries = []
    for matrix in (likelihood, likelihood.T):
        changes = np.linalg.norm(np.diff(matrix, axis=0), axis=1) / np.sqrt(matrix.shape[1])
        values = np.zeros(len(matrix) + 1)
        values[1:-1] = costs.boundary * np.log1p(np.mean(changes) / np.maximum(changes, 1e-7))
        boundaries.append(values)
    tb, sb = boundaries

    def walk(i, j, previous, score, matches):
        if (i, j) == z.shape:
            scores.append(score)
            for row, col in matches:
                expected_via[row, col] = max(expected_via[row, col], score)
            return
        def duration_cost(length):
            delta = np.log(length) - (costs.gap_log_mean - costs.gap_log_std ** 2)
            return costs.gap_duration * delta ** 2 / (2 * costs.gap_log_std ** 2)
        if previous != count:
            for length in range(1, z.shape[0] - i + 1):
                cost = (costs.gap_open + costs.gap_extend * (length - 1) + duration_cost(length)
                        + np.sum(teacher_gap[i:i + length]) + tb[i]
                        + (sb[j] if previous == count + 1 else 0))
                walk(i + length, j, count, score - cost, matches)
        if previous != count + 1:
            for length in range(1, z.shape[1] - j + 1):
                cost = (costs.gap_open + costs.gap_extend * (length - 1) + duration_cost(length)
                        + np.sum(student_gap[j:j + length]) + sb[j]
                        + (tb[i] if previous == count else 0))
                walk(i, j + length, count + 1, score - cost, matches)
        for state, (da, db) in enumerate(steps):
            if i + da > z.shape[0] or j + db > z.shape[1]:
                continue
            emission = _segment_score(likelihood, i, j, da, db)
            penalty = costs.rate * (da + db) * 0.5 * logs[state] ** 2
            if previous < count:
                penalty += costs.rate_change * abs(logs[state] - logs[previous])
            if previous == count:
                penalty += tb[i]
            if previous == count + 1:
                penalty += sb[j]
            cells = []
            for q in range(da):
                column = int(np.rint(np.clip((q + 0.5) * db / da - 0.5, 0, db - 1)))
                cells.append((i + q, j + column))
            for q in range(db):
                row = int(np.rint(np.clip((q + 0.5) * da / db - 0.5, 0, da - 1)))
                cells.append((i + row, j + q))
            walk(i + da, j + db, state, score + emission - penalty, matches + cells)

    walk(0, 0, count + 2, 0.0, [])
    _, _, via, score = _duration_lattice(z, steps, *vars(costs).values(), ah, bh)
    np.testing.assert_allclose(score, max(scores), atol=1e-5)
    np.testing.assert_allclose(via, expected_via, atol=1e-5)


CALIBRATED_SHAPE = DurationCosts(gap_extend=0.16, gap_duration=4.0,
                                 gap_log_mean=3.0, gap_log_std=0.64)


def ideal(left, right, costs=DurationCosts()):
    evidence = np.where(np.asarray(left)[:, None] == np.asarray(right)[None, :], 5.0, -8.0)
    return decode_duration(evidence, np.arange(len(left)) * 0.02 + 0.01,
                           np.arange(len(right)) * 0.02 + 0.01, costs=costs)


@pytest.mark.parametrize("costs", [DurationCosts(), CALIBRATED_SHAPE])
def test_sustained_content_has_continuous_stretch_and_still_rejoins(costs):
    left = list(range(12)) + [100] * 40 + list(range(20, 35))
    right = list(range(12)) + [100] * 16 + list(range(20, 35))
    a, b = ideal(left, right, costs)
    assert np.isfinite(a.source).all()
    assert np.all(np.diff(a.source) > 0)
    assert np.isfinite(b.source).all()
    assert abs(a.source[54] - b.t[30]) < 0.03
    assert np.all(a.path_run == a.path_run[0])


@pytest.mark.parametrize("kind", ["insert", "delete", "replace"])
@pytest.mark.parametrize("costs", [DurationCosts(), CALIBRATED_SHAPE])
def test_true_edits_remain_unmatched(kind, costs):
    prefix, middle, suffix, extra = list(range(15)), list(range(15, 26)), list(range(26, 46)), list(range(101, 114))
    left = prefix + (middle if kind != "insert" else []) + suffix
    right = prefix + (extra if kind != "delete" else []) + suffix
    a, b = ideal(left, right, costs)
    assert not np.any(a.status[np.isin(left, middle)] == 1)
    assert not np.any(b.status[np.isin(right, extra)] == 1)
    assert np.all(a.status[1:14] == 1)
    assert abs(a.source[left.index(suffix[1])] - b.t[right.index(suffix[1])]) < 0.02
    if kind == "delete":
        assert a.path_run[14] != a.path_run[left.index(suffix[1])]


@pytest.mark.parametrize("costs", [DurationCosts(), CALIBRATED_SHAPE])
def test_repetition_remains_ambiguous(costs):
    left = list(range(40))
    right = left[:22] + left[10:22] + left[22:]
    a, b = ideal(left, right, costs)
    assert np.all(a.status[12:20] != 1)
    assert np.all(b.status[12:20] != 1)
    assert a.status[28] == 1


@pytest.mark.parametrize("costs", [DurationCosts(), CALIBRATED_SHAPE])
def test_unrelated_recordings_are_not_forced_together(costs):
    a, b = decode_duration(np.full((25, 34), -9.0), np.arange(25) * 0.02,
                           np.arange(34) * 0.02, costs=costs)
    assert not np.isfinite(a.source).any()
    assert not np.isfinite(b.source).any()


@pytest.mark.parametrize("costs", [DurationCosts(), CALIBRATED_SHAPE])
def test_swapping_recordings_transposes_the_optimal_score(costs):
    z = np.random.default_rng(5).normal(size=(9, 12)).astype(np.float32)
    args = (rate_steps(), *vars(costs).values())
    forward = _duration_lattice(z, *args)
    reverse = _duration_lattice(z.T.copy(), *args)
    np.testing.assert_allclose(forward[-1], reverse[-1], atol=1e-5)
    np.testing.assert_allclose(forward[-2], reverse[-2].T, atol=1e-5)


def test_duration_costs_and_clocks_are_validated():
    with pytest.raises(ValueError):
        decode_duration(np.eye(2), [0, 0], [0, 1])
    with pytest.raises(ValueError):
        decode_duration(np.eye(2), [0, 1], [0, 1], costs=DurationCosts(rate=-1))
    with pytest.raises(ValueError):
        decode_duration(np.eye(2), [0, 1], [0, 1], costs=DurationCosts(gap_log_std=0))
    with pytest.raises(ValueError):
        decode_duration(np.eye(2), [0, 1], [0, 1], costs=DurationCosts(outlier_probability=1))
    with pytest.raises(ValueError, match="uniform frame clocks"):
        decode_duration(np.ones((3, 3)), [0, 0.02, 0.05], [0, 0.02, 0.04])
    with pytest.raises(ValueError, match="uniform frame clocks"):
        decode_duration(np.ones((3, 3)), [0, 0.02, 0.04], [0, 0.04, 0.08])
    with pytest.raises(ValueError, match="one-dimensional"):
        decode_duration(np.eye(2), [[0, 1]], [0, 1])


def test_acoustic_outlier_mixture_has_neutral_zero_and_bounded_negative_tail():
    z = np.asarray([[-1000, 0, 1000]], np.float32)
    mixed = _match_evidence(z, 0.3)
    assert mixed[0, 1] == pytest.approx(0.0, abs=1e-7)
    assert mixed[0, 0] == pytest.approx(np.log(0.3))
    assert mixed[0, 2] == pytest.approx(1000 + np.log(0.7))
    np.testing.assert_array_equal(_match_evidence(z, 0.0), z)


def test_runtime_uses_trained_boundary_head_when_guidance_is_enabled(monkeypatch):
    from types import SimpleNamespace

    import torch

    from aafa.robust_model import Runtime

    class Features:
        def __init__(self):
            self.x = np.zeros((2, 3), dtype=np.float32)
            self.t = np.array([0.01, 0.03])
            self.active = (0.0, 0.05)
            self.duration = 0.05

    class Model:
        phone_boundary_head = object()

        @staticmethod
        def __call__(teacher, student, mel):
            return torch.zeros((2, 2)), (torch.zeros(2), torch.zeros(2)), None

        @staticmethod
        def phone_boundary_pair_logits(teacher, student):
            return (
                torch.logit(torch.tensor([[0.9, 0.1], [0.1, 0.9]])),
                torch.logit(torch.tensor([[0.8, 0.2], [0.2, 0.8]])),
            )

    runtime = Runtime.__new__(Runtime)
    runtime.decoder = "affine"
    runtime.boundary_guidance_weight = 0.5
    runtime.model = Model()
    captured = {}

    def fake_decode(evidence, teacher_times, student_times, *, boundary_prior=None):
        captured["prior"] = boundary_prior
        axes = (SimpleNamespace(decoder="affine"), SimpleNamespace(decoder="affine"))
        return axes

    monkeypatch.setattr("aafa.robust_model.decode", fake_decode)
    track = Features()
    a, b = runtime.align(
        SimpleNamespace(cvec=track), SimpleNamespace(cvec=track, mel=None)
    )
    np.testing.assert_allclose(
        captured["prior"],
        [[
            0.5 * max(0.9 * 0.8, 0.1 * 0.2),
            0.5 * max(0.9 * 0.2, 0.1 * 0.8),
        ], [
            0.5 * max(0.1 * 0.8, 0.9 * 0.2),
            0.5 * max(0.1 * 0.2, 0.9 * 0.8),
        ]],
        atol=1e-6,
    )
    assert a.decoder == b.decoder == "affine+boundary"


def test_runtime_routes_duration_decoding_through_the_normal_alignment_entry():
    from aafa.features import Feat
    from aafa.robust_model import Encoded, Runtime
    features = np.eye(12, dtype=np.float32)
    times = np.arange(12) * 0.02 + 0.01
    track = Encoded(Feat(features, times, 0.24, (0, 0.24)))
    runtime = Runtime("cpu", decoder="duration")
    a, b = runtime.align(track, track)
    assert a.decoder == b.decoder == "duration"
    np.testing.assert_allclose(a.source, times)


def test_runtime_preserves_decoder_and_unmatched_status_on_silent_input():
    from aafa.features import Feat
    from aafa.robust_model import Encoded, Runtime
    times = np.arange(5) * 0.02 + 0.01
    track = Encoded(Feat(np.eye(5, dtype=np.float32), times, 0.1, (0, 0)))
    a, b = Runtime("cpu", decoder="duration").align(track, track)
    for result in (a, b):
        assert result.decoder == "duration"
        assert not np.isfinite(result.source).any()
        assert not result.status.any()


def test_runtime_passes_the_duration_stretch_bound(monkeypatch):
    import aafa.duration_decode as module
    from aafa.features import Feat
    from aafa.robust_model import Encoded, Runtime
    times = np.arange(5) * 0.02 + 0.01
    track = Encoded(Feat(np.eye(5, dtype=np.float32), times, 0.1, (0, 0.1)))
    original = module.decode_duration
    observed = {}
    def capture(*args, **kwargs):
        observed.update(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'decode_duration', capture)
    Runtime("cpu", decoder="duration", duration_maximum_stretch=1.5).align(track, track)
    assert observed['maximum_stretch'] == 1.5
