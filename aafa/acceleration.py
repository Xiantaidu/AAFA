"""Optional GPU scoring and TorchInductor/Triton; no model or optimizer state changes."""

from functools import lru_cache
import torch
from torch.nn import functional as F


def acoustic_channels(a, b):
    # Same float32 formula as partial_audio.pair_channels, excluding its unused 4th channel.
    a = F.normalize(a - 0.75 * a.mean(0), dim=-1, eps=1e-8)
    b = F.normalize(b - 0.75 * b.mean(0), dim=-1, eps=1e-8)
    z = a @ b.T
    i = torch.arange(a.shape[0], device=a.device)
    j = torch.arange(b.shape[0], device=b.device)
    context = 0.6 * z
    for d in (-2, 2):
        context = (
            context
            + 0.2
            * z[
                (i + d).clamp(0, a.shape[0] - 1)[:, None],
                (j + d).clamp(0, b.shape[0] - 1)[None, :],
            ]
        )
    contrast = context - 0.5 * (
        context.amax(1, keepdim=True) + context.amax(0, keepdim=True)
    )
    return torch.stack((z, context, contrast), dim=-1)


def fuse(a, b, v, teacher, student, prior, scale, offset):
    ac = acoustic_channels(a, b)
    coef = prior + scale * offset.tanh()
    return (
        ac @ coef[:3]
        + coef[3] * (v - v.detach().median())
        + coef[4]
        + 0.65
        * (torch.minimum(teacher.sigmoid()[:, None], student.sigmoid()[None, :]) - 0.5)
    )


@lru_cache(maxsize=1)
def compiled_fuse():
    # dynamic=True supports phrase lengths; fullgraph=True makes unsupported compilation explicit.
    # Compile only the tensor block: variable NumPy labels and audio transforms stay eager.
    from torch.utils._triton import has_triton

    if not has_triton():
        raise RuntimeError("Triton unavailable; use --acceleration torch or off")
    return torch.compile(fuse, backend="inductor", dynamic=True, fullgraph=True)


def configure(model, mode):
    if mode not in ("off", "torch", "triton"):
        raise ValueError(f"Unknown acceleration: {mode}")
    if mode == "triton":
        if model.offset.device.type != "cuda":
            raise ValueError("Triton requires CUDA; use --acceleration torch on CPU")
        compiled_fuse()
    model.acceleration = mode
