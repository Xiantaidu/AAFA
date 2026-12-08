import unittest
from unittest.mock import Mock

import numpy as np
from aafa.real_pair_finetune import select_hard_negative

from aafa.window_training import (
    add_hard_negative_context,
    crop_pair_window,
    warp_student_timeline,
)


class FixedRng:
    def __init__(self, random_values):
        self.random_values = iter(random_values)

    def random(self):
        try:
            return next(self.random_values)
        except StopIteration:
            return 0.0

    def uniform(self, low, high):
        return (low + high) / 2


class FixedCropRng:
    def random(self):
        return 0.0

    def uniform(self, low, high):
        return low

    def integers(self, high):
        return 0


class WindowTrainingTests(unittest.TestCase):
    def test_hard_negative_excludes_repeated_lyrics_even_in_different_segments(self):
        row = {"song_key": "song", "a_id": "A#1", "id": "positive",
               "phones_samples": [["a", 0, 1, 0, 1], ["SP", 1, 2, 1, 2]]}
        candidates = [("2", "repeat.wav", ("a",), "repeat")]
        index = {("song", 1): candidates}
        rng = np.random.default_rng(0)
        self.assertIsNone(select_hard_negative(row, 1, index, rng))
        candidates.append(("3", "different.wav", ("b", "a"), "different"))
        self.assertEqual(select_hard_negative(row, 1, index, rng), "different.wav")

    def test_timing_augmentation_leaves_consonants_untouched(self):
        wave = np.linspace(-0.2, 0.2, 24000, dtype=np.float32)
        phones = [["k", 0, 24000, 0, 24000]]
        segments = [["real_phone", 0, 24000, 0, 24000, 0]]

        altered, mapped, tags = warp_student_timeline(
            wave,
            phones,
            phones,
            segments,
            np.random.default_rng(5),
            sample_rate=48000,
        )

        self.assertEqual(tags, ("clean_timing",))
        self.assertTrue(np.array_equal(altered, wave))
        self.assertEqual(mapped, segments)

    def test_multiple_timing_edits_shift_following_labels_once(self):
        sample_rate = 48000
        wave = np.sin(2 * np.pi * 125 * np.arange(sample_rate) / sample_rate).astype(np.float32)
        vowels = [
            ["a", 4800, 19200, 4800, 19200],
            ["i", 24000, 38400, 24000, 38400],
        ]
        segments = [
            ["real_phone", 4800, 19200, 4800, 19200, 0],
            ["real_phone", 24000, 38400, 24000, 38400, 1],
            ["real_phone", 38400, 48000, 38400, 48000, 2],
        ]
        rng = Mock()
        rng.random.return_value = 0.0
        rng.integers.return_value = 2
        rng.choice.side_effect = [np.array([0, 1]), .72, 1.34]

        altered, mapped, tags = warp_student_timeline(wave, vowels, vowels, segments, rng, sample_rate)

        self.assertEqual(tags, ("vowel_time_warp",))
        self.assertEqual([row[3:5] for row in mapped], [[4800, 15652], [20452, 39160], [39160, 48760]])
        self.assertEqual(mapped[-1][4], len(altered))
        np.testing.assert_array_equal(altered[mapped[-1][3]:], wave[38400:])

    def test_random_crop_keeps_phone_mapping_inside_both_audio_crops(self):
        sample_rate = 1000
        segments = [
            ["real_phone", index * 500, (index + 1) * 500,
             index * 520, (index + 1) * 520, index]
            for index in range(12)
        ]
        student = np.zeros(12 * 520, dtype=np.float32)

        cropped, labels, teacher_crop, student_crop, tags = crop_pair_window(
            student,
            segments,
            FixedCropRng(),
            sample_rate,
            teacher_frames=12 * 500,
            probability=1.0,
            context_seconds=0.5,
        )

        self.assertEqual(tags, ("random_window",))
        self.assertIsNotNone(teacher_crop)
        self.assertIsNotNone(student_crop)
        self.assertLess(len(cropped), len(student))
        self.assertTrue(labels)
        self.assertTrue(all(row[1] >= 0 and row[3] >= 0 for row in labels))
        self.assertTrue(all(row[2] <= round((teacher_crop[1] - teacher_crop[0]) * sample_rate)
                            for row in labels))
        self.assertTrue(all(row[4] <= len(cropped) for row in labels))

    def test_hard_negative_prefix_shifts_positive_labels_and_marks_context(self):
        rng = FixedRng([0.0, 0.0])
        positive = np.ones(100, dtype=np.float32)
        negative = np.full(40, 0.5, dtype=np.float32)
        labels = [["real_phone", 0, 100, 0, 100, 0]]

        combined, shifted, tags = add_hard_negative_context(
            positive,
            labels,
            negative,
            rng,
            sample_rate=1000,
        )

        self.assertEqual(tags, ("hard_negative_prefix",))
        self.assertEqual(len(combined), 40 + 150 + 100)
        self.assertEqual(shifted[0][3], 190)
        self.assertEqual(shifted[0][4], 290)


if __name__ == "__main__":
    unittest.main()
