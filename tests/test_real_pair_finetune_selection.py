from __future__ import annotations

import unittest
from unittest.mock import patch
import sys

from aafa import real_pair_finetune
from aafa.real_pair_finetune import (
    checkpoint_selection_score,
    resume_config_matches,
    optimizer_state_with_added_parameters,
    ordered_real_pairs,
)


class RealPairCheckpointSelectionTests(unittest.TestCase):
    def test_real_pair_prefetch_preserves_order_cursor_and_supervision_options(self):
        from types import ModuleType
        from unittest.mock import patch

        rows = [{"id": str(index)} for index in range(6)]
        negative_index = {"song": ["negative"]}

        def prepared(row, epoch, seed, negatives, *, phone_type_language=None):
            return (row["id"], epoch, seed, negatives is negative_index, phone_type_language)

        fake_librosa = ModuleType("librosa")
        fake_effects = ModuleType("librosa.effects")
        fake_effects.pitch_shift = lambda *args, **kwargs: None
        fake_librosa.effects = fake_effects
        with (
            patch.dict(sys.modules, {
                "librosa": fake_librosa, "librosa.effects": fake_effects,
            }),
            patch("aafa.real_pair_finetune.prepare_real_pair", side_effect=prepared),
        ):
            serial = list(ordered_real_pairs(
                rows, 2, 2711, 0, negative_index, start=2,
                phone_type_language="auto",
            ))
            parallel = list(ordered_real_pairs(
                rows, 2, 2711, 2, negative_index, start=2,
                phone_type_language="auto",
            ))

        assert serial == parallel
        assert [row["id"] for row, _ in parallel] == ["2", "3", "4", "5"]
        assert all(item[1:] == (2, 2711, True, "auto") for _, item in parallel)

    def test_resume_allows_extending_total_epoch_target(self):
        saved = {"epochs": 6, "learning_rate": 2e-5, "optimizer": "adamw"}
        extended = {"epochs": 12, "learning_rate": 2e-5, "optimizer": "adamw"}

        self.assertTrue(resume_config_matches(saved, extended))

    def test_resume_allows_adding_boundary_supervision_to_legacy_run(self):
        saved = {"epochs": 6, "learning_rate": 2e-5, "optimizer": "adamw"}
        upgraded = {
            **saved,
            "phone_boundary_supervision": {"weight": 0.1},
        }
        self.assertTrue(resume_config_matches(saved, upgraded))

    def test_resume_migrates_only_legacy_paired_clip_validation(self):
        saved = {
            "training_data": "data",
            "validation_data": "data",
            "copyvocal_root": "old-local-path",
            "copyvocal_sliding_worker_sha256": None,
            "learning_rate": 2e-5,
        }
        current = {
            "training_data": "data",
            "validation_data": "data",
            "validation_protocol": "aafa_paired_clips_v1",
            "learning_rate": 2e-5,
        }
        self.assertTrue(resume_config_matches(saved, current))

    def test_resume_rejects_legacy_full_song_validation_protocol(self):
        saved = {
            "training_data": "train-data",
            "validation_data": "external-dev-data",
            "copyvocal_root": "old-local-path",
            "copyvocal_sliding_worker_sha256": "worker-hash",
            "learning_rate": 2e-5,
        }
        current = {
            "training_data": "train-data",
            "validation_data": "train-data",
            "validation_protocol": "aafa_paired_clips_v1",
            "learning_rate": 2e-5,
        }
        self.assertFalse(resume_config_matches(saved, current))

    def test_optimizer_state_upgrade_preserves_old_slots_and_adds_new_head(self):
        import torch

        old = torch.nn.Linear(3, 2)
        old_optimizer = torch.optim.AdamW(old.parameters(), lr=1e-3)
        old(torch.ones(1, 3)).sum().backward()
        old_optimizer.step()
        saved_state = old_optimizer.state_dict()

        new_head = torch.nn.Linear(2, 2)
        new_optimizer = torch.optim.AdamW(
            [*old.parameters(), *new_head.parameters()], lr=1e-3
        )
        migrated = optimizer_state_with_added_parameters(
            saved_state, new_optimizer, len(list(new_head.parameters()))
        )
        new_optimizer.load_state_dict(migrated)
        assert len(new_optimizer.state) == len(list(old.parameters()))
        new_optimizer.zero_grad(set_to_none=True)
        new_head(old(torch.ones(1, 3))).sum().backward()
        new_optimizer.step()
        assert len(new_optimizer.state) == len(list(old.parameters())) + len(
            list(new_head.parameters())
        )

    def test_resume_still_rejects_optimizer_schedule_changes(self):
        saved = {"epochs": 6, "learning_rate": 2e-5, "optimizer": "adamw"}
        changed = {"epochs": 12, "learning_rate": 3e-5, "optimizer": "adamw"}

        self.assertFalse(resume_config_matches(saved, changed))
    def test_cli_exposes_learning_rate_with_the_name_used_by_training(self):
        with patch.object(real_pair_finetune, "train") as train, patch.object(
            sys, "argv", ["train_real_pairs.py", "--learning-rate", "3e-5"]
        ):
            real_pair_finetune.main()

        args = train.call_args.args[0]
        self.assertEqual(args.learning_rate, 3e-5)
        self.assertFalse(hasattr(args, "lr"))

    def test_cli_exposes_phone_boundary_weight(self):
        with patch.object(real_pair_finetune, "train") as train, patch.object(
            sys, "argv", ["train_real_pairs.py", "--phone-boundary-weight", "0.15"]
        ):
            real_pair_finetune.main()

        args = train.call_args.args[0]
        self.assertEqual(args.phone_boundary_weight, 0.15)

    def test_cli_rejects_nonfinite_learning_rate(self):
        with patch.object(real_pair_finetune, "train"), patch.object(
            sys, "argv", ["train_real_pairs.py", "--learning-rate", "nan"]
        ):
            with self.assertRaisesRegex(ValueError, "epochs, learning rate"):
                real_pair_finetune.main()

    def test_coverage_wins_when_both_checkpoints_meet_hit50_guardrail(self):
        lower_coverage, lower_eligible = checkpoint_selection_score(0.96, 0.93)
        higher_coverage, higher_eligible = checkpoint_selection_score(0.91, 0.97)

        self.assertTrue(lower_eligible)
        self.assertTrue(higher_eligible)
        self.assertGreater(higher_coverage, lower_coverage)

    def test_checkpoint_below_hit50_guardrail_cannot_win_with_coverage(self):
        eligible, eligible_status = checkpoint_selection_score(0.90, 0.80)
        rejected, rejected_status = checkpoint_selection_score(0.899, 0.99)

        self.assertTrue(eligible_status)
        self.assertFalse(rejected_status)
        self.assertGreater(eligible, rejected)

    def test_fallback_prefers_hit50_if_no_checkpoint_meets_guardrail(self):
        lower_hit, _ = checkpoint_selection_score(0.89, 0.98)
        higher_hit, eligible = checkpoint_selection_score(0.899, 0.80)

        self.assertFalse(eligible)
        self.assertGreater(higher_hit, lower_hit)


if __name__ == "__main__":
    unittest.main()
