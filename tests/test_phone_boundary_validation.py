from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from aafa.real_pair_finetune import validate_phone_boundaries
from aafa.phone_types import boundary_event_metrics


def test_boundary_metrics_maximize_matches_before_minimizing_error():
    result = boundary_event_metrics([0.04, 0.08], [0.00, 0.05], tolerance_seconds=0.04)
    assert result["true_positive"] == 2


class PerfectBoundaryModel:
    phone_boundary_head = object()

    @staticmethod
    def phone_boundary_logits(features, side):
        logits = torch.full((len(features.t), 2), -10.0)
        for edge, events in enumerate(((0.0, 25.0), (25.0, 50.0))):
            for event in events:
                local_event = event - features.start
                if -0.03 <= local_event <= features.duration + 0.03:
                    index = int(np.abs(features.t - local_event).argmin())
                    logits[index, edge] = 10.0
        return logits


class FakeRuntime:
    model = PerfectBoundaryModel()

    def __init__(self):
        self.crops = []

    def teacher(self, reference):
        start, end = reference["crop"]
        self.crops.append((reference["path"], (start, end)))
        times = (np.arange(round((end - start) / 0.02)) + 0.5) * 0.02
        return SimpleNamespace(
            t=times,
            start=start,
            duration=end - start,
        )


def test_boundary_validation_slides_10_by_8_and_counts_each_event_once():
    rows = [{
        "a_feature_path": "dev/audio/song/a.wav",
        "b_feature_path": "dev/audio/song/b.wav",
        "a_duration_s": 50.0,
        "b_duration_s": 50.0,
        "teacher_textgrid_path": "textgrids/a.TextGrid",
        "student_textgrid_path": "textgrids/b.TextGrid",
    }]
    runtime = FakeRuntime()
    with patch(
        "aafa.phone_types.textgrid_phone_boundaries",
        return_value=([(0.0, 25.0), (25.0, 50.0)], []),
    ):
        result = validate_phone_boundaries(
            runtime, rows, "zh", window_seconds=10.0, window_step_seconds=8.0
        )

    assert len(runtime.crops) == 12  # two recordings × six windows
    assert result["recordings"] == 2
    assert result["chunks_processed"] == 12
    assert result["chunk_seconds"] == 10.0
    assert result["chunk_step_seconds"] == 8.0
    assert result["chunk_overlap_seconds"] == 2.0
    assert result["overlap_aggregation"].startswith("midpoint ownership")
    for edge in ("onset", "offset"):
        assert result[edge]["precision"] == 1.0
        assert result[edge]["recall"] == 1.0
        assert result[edge]["f1"] == 1.0
        assert result[edge]["true_positive"] == 8
        assert result[edge]["reference_events"] == 8


def test_threshold_sweep_reuses_inference_and_matches_single_threshold_reports():
    rows = [{"a_feature_path": "A.wav", "b_feature_path": "B.wav",
             "teacher_textgrid_path": "A.TextGrid", "student_textgrid_path": "B.TextGrid",
             "a_duration_s": 50., "b_duration_s": 50.}]
    runtime = FakeRuntime()
    with patch("aafa.phone_types.textgrid_phone_boundaries",
               return_value=([(0., 25.), (25., 50.)], [])):
        result = validate_phone_boundaries(runtime, rows, "zh", thresholds=[.2, .5, .8])
        assert len(runtime.crops) == 12
        assert len(result["threshold_sweep"]) == 3
        for entry in result["threshold_sweep"]:
            single = validate_phone_boundaries(FakeRuntime(), rows, "zh", threshold=entry["threshold"])
            for key in ("onset", "offset", "combined", "by_head"):
                assert entry[key] == single[key]


def test_peaks_cannot_match_another_recording_or_borrow_from_another_role():
    class Model:
        phone_boundary_head = object()

        def phone_boundary_logits(self, features, side):
            logits = torch.full((len(features.t), 2), -10.0)
            # A's 0.70 belongs to B. The extra teacher prediction near A's
            # onset cannot make up for a missing student prediction either.
            if features.path.stem == "A" and side == "teacher":
                for event in (.20, .25, .70):
                    logits[np.abs(features.t - event).argmin(), 0] = 10.
            return logits

    rt = SimpleNamespace(model=Model(), teacher=lambda ref: SimpleNamespace(
        path=ref["path"], t=np.arange(.005, 1, .01),
    ))
    rows = [{"a_feature_path": "A.wav", "b_feature_path": "B.wav",
             "teacher_textgrid_path": "A.TextGrid", "student_textgrid_path": "B.TextGrid",
             "a_duration_s": 1., "b_duration_s": 1.}]
    with patch("aafa.phone_types.textgrid_phone_boundaries",
               side_effect=lambda path, lang: ([(.225 if path.stem == "A" else .70, .9)], [])):
        result = validate_phone_boundaries(rt, rows, "zh", tolerance_seconds=.035)
    assert result["onset"]["true_positive"] == 1
    assert result["onset"]["false_positive"] == 2
    assert result["onset"]["false_negative"] == 3
    assert result["by_head"]["student"]["onset"]["true_positive"] == 0
