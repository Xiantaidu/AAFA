"""Single-device Muon updates with AdamW for parameters Muon should not handle."""

from __future__ import annotations

import math

import torch


def _orthogonalize(update: torch.Tensor, steps: int) -> torch.Tensor:
    if update.ndim != 2:
        raise ValueError("Muon expects matrix-shaped parameters")

    original_rows, original_columns = update.shape
    if update.device.type == "cuda" and torch.cuda.is_bf16_supported():
        result = update.to(torch.bfloat16)
    else:
        result = update.float()
    if original_rows > original_columns:
        result = result.mT

    result = result / (result.norm() + 1e-7)
    for _ in range(steps):
        gram = result @ result.mT
        correction = -4.7750 * gram + 2.0315 * (gram @ gram)
        result = 3.4445 * result + correction @ result

    if original_rows > original_columns:
        result = result.mT
    result = result * math.sqrt(max(1.0, original_rows / original_columns))
    return result.to(dtype=update.dtype)


class SingleDeviceMuon(torch.optim.Optimizer):
    """Muon for dense matrix weights on one device."""

    def __init__(
        self,
        parameters,
        *,
        learning_rate: float,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        orthogonalization_steps: int = 5,
    ):
        parameters = list(parameters)
        if not parameters:
            raise ValueError("Muon needs at least one matrix parameter")
        if any(parameter.ndim != 2 for parameter in parameters):
            raise ValueError("Muon parameter groups must contain only matrices")
        if learning_rate <= 0 or orthogonalization_steps < 1:
            raise ValueError("Muon learning rate and iteration count must be positive")
        super().__init__(
            parameters,
            {
                "lr": learning_rate,
                "weight_decay": weight_decay,
                "momentum": momentum,
                "orthogonalization_steps": orthogonalization_steps,
            },
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")

                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                momentum_buffer = state["momentum_buffer"]
                momentum_buffer.lerp_(parameter.grad, 1.0 - group["momentum"])
                update = parameter.grad.lerp_(momentum_buffer, group["momentum"])
                update = _orthogonalize(update, group["orthogonalization_steps"])

                parameter.mul_(1.0 - group["lr"] * group["weight_decay"])
                parameter.add_(update, alpha=-group["lr"])

        return loss


class MuonWithAdamW:
    """Keep Muon and AdamW state together behind the training-loop interface."""

    def __init__(
        self,
        muon_parameters,
        adamw_parameters,
        *,
        muon_learning_rate: float,
        adamw_learning_rate: float,
        muon_weight_decay: float = 0.002,
        weight_decay: float = 0.01,
        orthogonalization_steps: int = 5,
    ):
        self.muon = SingleDeviceMuon(
            muon_parameters,
            learning_rate=muon_learning_rate,
            weight_decay=muon_weight_decay,
            orthogonalization_steps=orthogonalization_steps,
        )
        self.adamw = torch.optim.AdamW(
            list(adamw_parameters),
            lr=adamw_learning_rate,
            weight_decay=weight_decay,
        )

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.muon.step()
        self.adamw.step()

    def state_dict(self):
        return {
            "muon": self.muon.state_dict(),
            "adamw": self.adamw.state_dict(),
        }

    def load_state_dict(self, state):
        if set(state) != {"muon", "adamw"}:
            raise ValueError("Checkpoint does not contain Muon and AdamW states")
        self.muon.load_state_dict(state["muon"])
        self.adamw.load_state_dict(state["adamw"])
