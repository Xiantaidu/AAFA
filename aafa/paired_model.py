"""Teacher/student correspondence, plus explicit support on either side of an inserted/rest gap."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .adapter import Adapter
from .features import LAYER
from .alignment import _path

FORMAT = "aafa-copyvocal-v1"  # Legacy checkpoint identifier; keep for old model files.


class VocalAdapter(Adapter):
    def __init__(self, device):
        super().__init__(device)

        def head():
            net = nn.Sequential(
                nn.Linear(self.dim + 2, 48), nn.SiLU(), nn.Linear(48, 1)
            )
            nn.init.constant_(net[-1].bias, 1.5)
            return net.to(self.device)

        self.teacher_support = head()
        self.student_support = head()
        self.eval()

    def forward(self, a, b):
        x, y = self.frame_embeddings(a, b)
        sim = x @ y.T

        def inputs(x, z):
            return torch.cat(
                [x, z.amax(1, keepdim=True), z.mean(1, keepdim=True)], dim=-1
            )

        return (
            sim,
            self.teacher_support(inputs(x, sim)).squeeze(-1),
            self.student_support(inputs(y, sim.T)).squeeze(-1),
        )

    def small_state(self):
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("backbone.")
        }

    def load_small(self, ck):
        if ck.get("format") != FORMAT or ck.get("cvec_layer") != LAYER:
            raise ValueError("Not a compatible AAFA paired adapter checkpoint")
        expected = set(self.small_state())
        state = ck["trainable"]
        if set(state) != expected:
            raise ValueError("Incomplete adapter state")
        for name in ("proj", "teacher_support", "student_support"):
            getattr(self, name).load_state_dict(
                {
                    k.split(".", 1)[1]: v
                    for k, v in state.items()
                    if k.startswith(name + ".")
                },
                strict=True,
            )


def correspondence(segments, t, sr, reverse=False):
    # Group id changes at an insertion OR deletion, even if that side has zero samples.
    pos = np.asarray(t) * sr
    targets = np.full(len(t), np.nan)
    group = np.full(len(t), -1, dtype=np.int64)
    g = 0
    for kind, s, e, u, v, _ in segments:
        if reverse:
            s, e, u, v = u, v, s, e
        if kind == "unknown_gap":
            group[(pos >= s) & (pos < e)] = -2
            g += 1
            continue
        if s == e or u == v:
            g += 1
            continue
        ix = (pos >= s) & (pos < e)
        targets[ix] = (u + (pos[ix] - s) * (v - u) / (e - s)) / sr
        group[ix] = g
    return targets, group


def supervision_loss(result, ta, tb, lab, *, collect_metrics=True):
    sim, ah, bh = result
    sr = lab["sample_rate"]
    segs = lab["segments_samples"]
    pa, ga = correspondence(segs, ta, sr)
    pb, gb = correspondence(segs, tb, sr, True)

    def direction(z, target, g, q, h):
        i = np.flatnonzero(g >= 0)
        j = np.flatnonzero(h >= 0)
        groupmatch = g[i, None] == h[None, j]
        delta = q[None, j] - target[i, None]
        good = np.any(groupmatch & (np.abs(delta) <= 0.065), axis=1)
        i = i[good]
        groupmatch = groupmatch[good]
        delta = delta[good]
        if not len(i):
            raise ValueError("No supported frame pair")
        logits = (
            z[torch.as_tensor(i, device=z.device)][
                :, torch.as_tensor(j, device=z.device)
            ]
            / 0.065
        )
        kernel = torch.as_tensor(
            -0.5 * (delta / 0.020) ** 2, device=z.device, dtype=torch.float32
        )
        mask = torch.as_tensor(groupmatch & (np.abs(delta) <= 0.065), device=z.device)
        prob = kernel.masked_fill(~mask, -torch.inf).softmax(-1)
        return -(prob * F.log_softmax(logits, -1)).sum(-1).mean()

    def support(z, g):
        # -2 means annotation-unknown, never an unmatched negative example.
        # Keep labels on CPU to avoid CUDA any/nonzero synchronizations.
        yes, no = np.flatnonzero(g >= 0), np.flatnonzero(g == -1)
        terms = []
        if len(yes) and len(no):
            positive = F.binary_cross_entropy_with_logits(
                z[torch.as_tensor(yes, device=z.device)],
                torch.ones(len(yes), device=z.device, dtype=z.dtype),
            )
            negative = F.binary_cross_entropy_with_logits(
                z[torch.as_tensor(no, device=z.device)],
                torch.zeros(len(no), device=z.device, dtype=z.dtype),
            )
            return (positive + negative) * 0.5
        if len(yes):
            terms.append(F.softplus(-z[torch.as_tensor(yes, device=z.device)]).mean())
        if len(no):
            terms.append(F.softplus(z[torch.as_tensor(no, device=z.device)]).mean())
        return torch.stack(terms).mean() if terms else z.sum() * 0.0

    timing = 0.5 * (direction(sim, pa, ga, tb, gb) + direction(sim.T, pb, gb, ta, ga))
    maskloss = 0.5 * (support(ah, ga) + support(bh, gb))
    if not collect_metrics:
        # Robust training discarded these Python floats, but converting them still
        # made the CPU wait for the GPU twice per loss call.
        return timing + 0.30 * maskloss, {}
    return timing + 0.30 * maskloss, {
        "timing": float(timing.detach()),
        "support": float(maskloss.detach()),
        "unmatched_teacher_frames": int((ga == -1).sum()),
        "unmatched_student_frames": int((gb == -1).sum()),
    }


def lookup(sim, teacher, student, teacher_ok, student_ok, queries):
    """Query a monotone pair map without filling unsupported audio on either side."""
    t = teacher.t
    s = student.t
    ti = np.flatnonzero(teacher_ok & (t >= teacher.active[0]) & (t < teacher.active[1]))
    si = np.flatnonzero(student_ok & (s >= student.active[0]) & (s < student.active[1]))
    out = np.full(len(queries), np.nan)
    if len(ti) == 0 or len(si) == 0:
        return out
    path = _path(
        np.ascontiguousarray(1 - np.clip(sim[np.ix_(ti, si)], -1, 1), dtype="float32")
    )
    sj = si[np.rint(path).astype(int)]
    student_run = np.cumsum(~student_ok)
    half = 0.5 * (float(np.median(np.diff(t))) if len(t) > 1 else 0.02)
    # Split on teacher holes and jumps over excluded student samples; monotone zero-order hold at a splice.
    splits = np.flatnonzero((np.diff(ti) > 1) | (np.diff(student_run[sj]) > 0)) + 1
    for inds in np.split(np.arange(len(ti)), splits):
        tx = t[ti[inds]]
        sy = s[sj[inds]]
        sel = (queries >= max(teacher.active[0], tx[0] - half)) & (
            queries < min(teacher.active[1], tx[-1] + half)
        )
        out[sel] = np.interp(queries[sel], tx, sy)
    return out
