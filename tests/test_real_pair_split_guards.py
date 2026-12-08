import unittest

from aafa.real_pair_finetune import (
    _phone_boundary_anchors,
    assert_pair_splits_disjoint,
    prepare_real_pair,
)


def pair(song, singer_a, singer_b, recording_a, recording_b):
    return {
        "song_key": song,
        "a_singer": singer_a,
        "b_singer": singer_b,
        "a_source_md5": recording_a,
        "b_source_md5": recording_b,
    }


class RealPairSplitGuardTests(unittest.TestCase):
    def test_pause_boundaries_are_not_validation_anchors(self):
        anchors = _phone_boundary_anchors(
            [
                ["a", 0, 4800, 100, 4900],
                ["SP", 4800, 9600, 4900, 9700],
                ["i", 9600, 14400, 9700, 14500],
            ]
        )

        self.assertEqual(len(anchors), 4)

    def test_phone_type_labels_use_transformed_student_intervals(self):
        import numpy as np
        from unittest.mock import patch

        phone_samples = [
            ["a", 0, 12_000, 0, 12_000],
            ["sh", 12_000, 24_000, 12_000, 24_000],
            ["SP", 24_000, 30_000, 24_000, 30_000],
        ]
        segments = [
            ["real_phone", 0, 12_000, 0, 12_000, 0],
            ["real_phone", 12_000, 24_000, 12_000, 24_000, 1],
            ["unknown_gap", 24_000, 30_000, 24_000, 30_000, -2],
        ]
        row = {
            "id": "type-test", "a_path": "a.wav", "b_path": "b.wav",
            "a_feature_path": "a.wav", "b_feature_path": "b.wav",
            "a_duration_s": 0.625, "b_duration_s": 0.625,
            "phones_samples": phone_samples, "segments_samples": segments,
        }
        wave = np.ones(30_000, dtype=np.float32)
        with (
            patch("aafa.real_pair_finetune.read", return_value=wave),
            patch("aafa.real_pair_finetune.student_augment", side_effect=lambda w, *a, **k: (w, ("clean",))),
            patch("aafa.real_pair_finetune.warp_student_timeline", side_effect=lambda w, p, v, s, *a: (w, s, ("clean_timing",))),
            patch("aafa.real_pair_finetune.crop_pair_window", return_value=(wave, segments, None, None, ("full_window",))),
            patch("aafa.real_pair_finetune.select_hard_negative", return_value=None),
            patch("aafa.real_pair_finetune.add_hard_negative_context", side_effect=lambda w, s, *a: (w, s, ("no_hard_negative",))),
        ):
            prepared = prepare_real_pair(row, 0, 1, phone_type_language="auto")

        intervals = prepared["label"]["phone_type_intervals_samples"]
        self.assertEqual(intervals["teacher"], [[0, 0, 12_000], [1, 12_000, 24_000]])
        self.assertEqual(intervals["student"], [[0, 0, 12_000], [1, 12_000, 24_000]])
        self.assertNotIn([1, 24_000, 30_000], intervals["teacher"])
        boundaries = prepared["label"]["phone_boundary_intervals_samples"]
        self.assertEqual(
            boundaries["teacher"],
            [[0, 12_000, True, True], [12_000, 24_000, True, True]],
        )
        self.assertEqual(boundaries["student"], boundaries["teacher"])

    def test_phone_type_validation_chunks_and_deduplicates_long_recordings(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np
        import torch

        from aafa.real_pair_finetune import validate_phone_types

        class Model:
            phone_type_head = object()

            @staticmethod
            def phone_type_logits(features, side):
                return torch.tensor([[2.0, 0.0]]).repeat(len(features.t), 1)

        class Runtime:
            model = Model()

            def __init__(self):
                self.crops = []

            def teacher(self, reference):
                crop = reference["crop"]
                self.crops.append((reference["path"], crop))
                duration = crop[1] - crop[0]
                return SimpleNamespace(
                    t=(np.arange(round(duration / 0.02)) + 0.5) * 0.02
                )

        rows = [{
            "a_feature_path": "dev/audio/song/a.wav",
            "b_feature_path": "dev/audio/song/b.wav",
            "a_duration_s": 50.0,
            "b_duration_s": 50.0,
            "teacher_textgrid_path": "annotations/a.TextGrid",
            "student_textgrid_path": "annotations/b.TextGrid",
        }]
        runtime = Runtime()
        textgrid_paths = []

        def phone_intervals(path, language):
            textgrid_paths.append(Path(path))
            return [[0, 0.0, 25.0], [1, 25.0, 50.0]], ["SP"]

        with patch(
            "aafa.phone_types.textgrid_intervals",
            side_effect=phone_intervals,
        ):
            result = validate_phone_types(
                runtime, [rows[0], rows[0]], "zh",
                window_seconds=10.0, window_step_seconds=8.0,
            )

        # Two unique tracks × six overlapping windows; duplicate pair rows do
        # not re-extract a recording and midpoint ownership prevents double count.
        assert len(runtime.crops) == 12
        assert result["recordings"] == 2
        assert result["chunks_processed"] == 12
        assert all(end - start <= 10.0 for _, (start, end) in runtime.crops)
        assert result["chunk_seconds"] == 10.0
        assert result["chunk_step_seconds"] == 8.0
        assert result["chunk_overlap_seconds"] == 2.0
        assert result["overlap_aggregation"].startswith("midpoint ownership")
        assert sorted(start for _, (start, _) in runtime.crops) == sorted(
            [0.0, 8.0, 16.0, 24.0, 32.0, 40.0] * 2
        )
        assert result["ignored_textgrid_labels"] == ["SP"]
        assert all("annotations" in path.parts for path in textgrid_paths)

    def test_accepts_song_recording_and_singer_disjoint_splits(self):
        assert_pair_splits_disjoint(
            [pair("train-song", 1, 2, "train-a", "train-b")],
            [pair("valid-song", 3, 4, "valid-a", "valid-b")],
        )

    def test_allows_singer_overlap_when_songs_and_recordings_are_disjoint(self):
        assert_pair_splits_disjoint(
            [pair("train-song", 1, 2, "train-a", "train-b")],
            [pair("valid-song", 2, 3, "valid-a", "valid-b")],
        )

    def test_rejects_recording_leakage_across_pair_sides(self):
        with self.assertRaisesRegex(ValueError, "recordings"):
            assert_pair_splits_disjoint(
                [pair("train-song", 1, 2, "same-audio", "train-b")],
                [pair("valid-song", 3, 4, "valid-a", "same-audio")],
            )


if __name__ == "__main__":
    unittest.main()
