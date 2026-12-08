import unittest

import torch

from aafa.muon_optimizer import MuonWithAdamW
from aafa.real_pair_finetune import _split_muon_parameters


class MuonOptimizerTests(unittest.TestCase):
    def test_only_contentvec_projection_matrices_use_muon(self):
        named_parameters = [
            ("base.proj.1.weight", torch.nn.Parameter(torch.zeros(256, 768))),
            (
                "base.backbone.audio_input_proj.1.weight",
                torch.nn.Parameter(torch.zeros(256, 768)),
            ),
            (
                "base.teacher_support.0.weight",
                torch.nn.Parameter(torch.zeros(48, 258)),
            ),
            ("base.proj.0.weight", torch.nn.Parameter(torch.ones(768))),
        ]

        muon_parameters, adamw_parameters = _split_muon_parameters(named_parameters)

        self.assertEqual(len(muon_parameters), 2)
        self.assertEqual(len(adamw_parameters), 2)
        self.assertEqual(sum(parameter.numel() for parameter in muon_parameters), 393216)
        self.assertEqual(sum(parameter.numel() for parameter in adamw_parameters), 48 * 258 + 768)

    def test_hybrid_step_and_optimizer_state_round_trip(self):
        matrix = torch.nn.Parameter(torch.randn(5, 3))
        bias = torch.nn.Parameter(torch.randn(3))
        optimizer = MuonWithAdamW(
            [matrix],
            [bias],
            muon_learning_rate=1e-3,
            adamw_learning_rate=2e-5,
        )
        initial_matrix = matrix.detach().clone()
        initial_bias = bias.detach().clone()

        loss = matrix.square().mean() + bias.square().mean()
        loss.backward()
        optimizer.step()

        self.assertFalse(torch.equal(matrix, initial_matrix))
        self.assertFalse(torch.equal(bias, initial_bias))
        self.assertTrue(torch.isfinite(matrix).all())
        self.assertTrue(torch.isfinite(bias).all())

        restored_matrix = torch.nn.Parameter(matrix.detach().clone())
        restored_bias = torch.nn.Parameter(bias.detach().clone())
        restored = MuonWithAdamW(
            [restored_matrix],
            [restored_bias],
            muon_learning_rate=1e-3,
            adamw_learning_rate=2e-5,
        )
        restored.load_state_dict(optimizer.state_dict())

        self.assertEqual(
            restored.muon.state[restored_matrix]["momentum_buffer"].shape,
            matrix.shape,
        )
        self.assertIn("step", restored.adamw.state[restored_bias])

    def test_muon_rejects_non_matrix_parameters(self):
        with self.assertRaisesRegex(ValueError, "only matrices"):
            MuonWithAdamW(
                [torch.nn.Parameter(torch.zeros(4))],
                [torch.nn.Parameter(torch.zeros(1))],
                muon_learning_rate=1e-3,
                adamw_learning_rate=2e-5,
            )


if __name__ == "__main__":
    unittest.main()
