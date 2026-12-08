"""AAFA paired-audio adapter over the local JEBF-compatible backbone."""

import random
import os
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .dataset import ROOT, OUT, records, dump
from .features import LAYER
from .backbones import JEBFBackbone

CKPT = OUT / "adapter.pt"
BASE_CHECKPOINT = Path(
    os.environ.get("AAFA_BASE_CHECKPOINT", ROOT / "weights" / "aafa_jebf_base.pt")
).expanduser()
BACKBONE_KWARGS = {
    "dim": 256,
    "num_layers": 8,
    "num_heads": 8,
    "head_dim": 64,
    "attn_type": "joint",
    "ffn_type": "glu",
    "qk_norm": True,
    "use_rope": True,
}


def base_checkpoint(path=None):
    checkpoint = Path(path).expanduser() if path else BASE_CHECKPOINT
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing AAFA JEBF base checkpoint: {checkpoint}. Set AAFA_BASE_CHECKPOINT "
            "or place the compatible weights at the configured default path. AAFA does not require the TIFA Python repository."
        )
    return checkpoint.resolve()


class Adapter(nn.Module):
    def __init__(self, device, base_checkpoint_path=None):
        super().__init__()
        self.device = torch.device(device)
        try:
            p = base_checkpoint(base_checkpoint_path)
        except FileNotFoundError:
            if os.environ.get("AAFA_ALLOW_RANDOM_BASE") != "1":
                raise
            p = None
        self.base_checkpoint = str(p) if p is not None else None
        self.base_checkpoint_sha256 = None
        if p is not None:
            with p.open("rb") as stream:
                self.base_checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        self.dim = 256
        out = self.dim + 256
        if p is None:
            # Tests opt into random weights explicitly. Keep them repeatable
            # without advancing the caller's training RNG state.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(2711)
                self.backbone = JEBFBackbone(
                    80, 256, out, out, **BACKBONE_KWARGS
                )
        else:
            self.backbone = JEBFBackbone(
                80, 256, out, out, **BACKBONE_KWARGS
            )
        if p is not None:
            source = torch.load(p, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
            prefix = "model.backbone."
            self.backbone.load_state_dict(
                {k[len(prefix) :]: v for k, v in source.items() if k.startswith(prefix)},
                strict=True,
            )
        else:
            # Random test weights have no pretrained layer-scale values. Give
            # joint-attention layers a measurable signal for cross-stream tests.
            with torch.no_grad():
                for name, parameter in self.backbone.named_parameters():
                    if "layer_scale_jpac_" in name:
                        parameter.fill_(0.1)
        self.backbone.requires_grad_(False)
        self.proj = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, self.dim)
        )
        self.to(self.device)
        self.eval()

    def contextual_frames(self, a, b):
        """Return unnormalized teacher/student features after joint attention."""
        x = torch.as_tensor(b.x, device=self.device)[None]
        y = torch.as_tensor(a.x, device=self.device)[None]
        mb = torch.ones(x.shape[:2], dtype=torch.bool, device=self.device)
        ma = torch.ones(y.shape[:2], dtype=torch.bool, device=self.device)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            eb, ea = self.backbone(x, self.proj(y), mb, ma)
        return ea[0, :, : self.dim].float(), eb[0, :, : self.dim].float()

    def frame_embeddings(self, a, b):
        a1, b1 = self.contextual_frames(a, b)
        return F.normalize(a1, dim=-1), F.normalize(b1, dim=-1)

    def forward(self, a, b):
        a1, b1 = self.frame_embeddings(a, b)
        return a1 @ b1.T

    def restore(self, path=CKPT):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["cvec_layer"] != LAYER:
            raise ValueError("Wrong ContentVec layer")
        self.proj.load_state_dict(ck["proj"])
        self.eval()


def anchor_loss(sim, fa, fb, anchors):
    def direction(mat, at, bt, p, q):
        # Sparse supervision: no linear interpolation between real phone boundaries.
        ids = np.abs(at[None, :] - p[:, None]).argmin(axis=1)
        delta = torch.as_tensor(
            bt[None, :] - q[:, None], device=mat.device, dtype=torch.float32
        )
        targets = torch.softmax(-0.5 * (delta / 0.026) ** 2, dim=1)
        return (
            -(
                targets
                * F.log_softmax(
                    mat[torch.as_tensor(ids, device=mat.device)] / 0.065, dim=-1
                )
            )
            .sum(-1)
            .mean()
        )

    p, q = np.asarray(anchors).T
    return 0.5 * (direction(sim, fa.t, fb.t, p, q) + direction(sim.T, fb.t, fa.t, q, p))


def train(fs, epochs=1, max_real=None):
    if epochs < 1 or (max_real is not None and max_real < 1):
        raise ValueError("Training counts must be positive")
    seed = 2701
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = [r for r in records(OUT / "pairs.jsonl") if r["split"] == "train"]
    net = Adapter(fs.device)
    opt = torch.optim.AdamW(net.proj.parameters(), lr=5e-4, weight_decay=0.01)
    steps = {"real": 0, "warp": 0}
    history = []

    def step(fa, fb, anchors, kind):
        opt.zero_grad(set_to_none=True)
        loss = anchor_loss(net(fa, fb), fa, fb, anchors)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")
        loss.backward()
        nn.utils.clip_grad_norm_(net.proj.parameters(), 1.0)
        opt.step()
        steps[kind] += 1
        return float(loss.detach())

    for epoch in range(epochs):
        order = rows[:]
        rng.shuffle(order)
        losses = []
        for i, p in enumerate(order[:max_real]):
            a, b = p["a"], p["b"]
            labels = np.array(p["anchors"])
            if rng.random() < 0.5:
                a, b = b, a
                labels = labels[:, ::-1]
            fa = fs.get(a, "cvec")
            fb = fs.get(b, "mel")
            losses.append(step(fa, fb, labels, "real"))
            if i % 4 == 0:
                variant = "warp:" + str(rng.randrange(2**28))
                fb = fs.get(a, "mel", variant)
                x = np.arange(fa.active[0] + 0.03, fa.active[1] - 0.03, 0.04)
                if len(x):
                    losses.append(
                        step(
                            fa,
                            fb,
                            np.column_stack([x, np.interp(x, *fb.knots.T)]),
                            "warp",
                        )
                    )
            if (i + 1) % 100 == 0:
                print(
                    "train epoch",
                    epoch + 1,
                    "real",
                    i + 1,
                    "loss",
                    round(float(np.mean(losses[-100:])), 3),
                    flush=True,
                )
        history.append(float(np.mean(losses)))
    file = CKPT if max_real is None else OUT / "smoke" / "adapter.pt"
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    torch.save(
        {
            "proj": {k: v.cpu() for k, v in net.proj.state_dict().items()},
            "cvec_layer": LAYER,
            "steps": steps,
        },
        tmp,
    )
    tmp.replace(file)
    dump(
        file.with_suffix(".json"),
        {
            "seed": seed,
            "epochs": epochs,
            "steps": steps,
            "mean_losses": history,
            "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
            "teacher": "tifa_output/phone_times",
            "base_checkpoint_sha256": net.base_checkpoint_sha256,
            "synthetic": "known piecewise warp",
            "songs": sorted({r["song"] for r in rows}),
        },
    )
    print("saved", file, steps, flush=True)
