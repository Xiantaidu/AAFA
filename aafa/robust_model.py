"""AAFA's two-waveform model and paired-audio alignment decoder."""

from dataclasses import dataclass
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .features import Features, LAYER
from .paired_model import (
    VocalAdapter,
    FORMAT as BASE_FORMAT,
    correspondence,
    supervision_loss,
)
from .synthetic_validation import feature
from .partial_audio import DEFAULT, pair_channels, decode

FORMAT = "aafa-voiced-edit-v1"  # original hybrid checkpoint
DUAL_FORMAT = "aafa-voiced-edit-dual-cvec-v1"


def checkpoint_features(state):
    if state.get("format") == FORMAT:
        return "hybrid"
    if state.get("format") == DUAL_FORMAT:
        return "dual-cvec"
    raise ValueError("Not a robust-AAFA checkpoint")


class EditModel(nn.Module):
    def __init__(self, device, features="dual-cvec"):
        super().__init__()
        if features not in ("dual-cvec", "hybrid"):
            raise ValueError(f"Unknown input features: {features}")
        self.features = features
        self.acceleration = "off"
        self.base = VocalAdapter(device)
        if features == "dual-cvec":
            # Replace the pretrained 80-bin audio projection, not the surrounding JEBF layers.
            # This independent trainable projection lives under backbone.* and is saved explicitly.
            self.base.backbone.audio_input_proj = deepcopy(self.base.proj)
        self.offset = nn.Parameter(torch.zeros(5, device=device))
        self.register_buffer("prior", torch.tensor(DEFAULT, device=device))
        self.register_buffer(
            "scale", torch.tensor([1.0, 2.0, 1.0, 2.0, 0.8], device=device)
        )
        self.phone_type_head = None
        self.phone_type_weight = 0.0
        self.phone_boundary_head = None
        self.phone_boundary_weight = 0.0
        self.phone_boundary_source = "projection"
        from .phone_types import BOUNDARY_TARGET_VERSION
        self.phone_boundary_target_version = BOUNDARY_TARGET_VERSION

    def enable_phone_types(self, weight):
        from .phone_types import PhoneTypeHead

        if self.features != "dual-cvec" or not np.isfinite(weight) or weight <= 0:
            raise ValueError("Phone types require dual-cvec and a positive finite weight")
        if self.phone_type_head is None:
            self.phone_type_head = PhoneTypeHead(self.base.proj[-1].out_features).to(self.offset.device)
        self.phone_type_weight = float(weight)

    def enable_phone_boundaries(self, weight, architecture="conv3", source="projection"):
        from .phone_types import PhoneBoundaryHead, ResidualPhoneBoundaryHead

        if self.features != "dual-cvec" or not np.isfinite(weight) or weight <= 0:
            raise ValueError("Phone boundaries require dual-cvec and a positive finite weight")
        heads = {"conv3": PhoneBoundaryHead, "residual": ResidualPhoneBoundaryHead}
        if architecture not in heads:
            raise ValueError(f"Unknown phone-boundary architecture: {architecture}")
        if source not in ("projection", "backbone"):
            raise ValueError(f"Unknown phone-boundary source: {source}")
        if self.phone_boundary_head is None:
            self.phone_boundary_head = heads[architecture](
                self.base.dim if source == "backbone" else self.base.proj[-1].out_features
            ).to(self.offset.device)
        elif (self.phone_boundary_head.architecture != architecture
              or self.phone_boundary_source != source):
            raise ValueError("Boundary architecture differs (including feature source); explicitly reset the head for a new run")
        self.phone_boundary_source = source
        self.phone_boundary_weight = float(weight)

    def phone_boundary_logits(self, features, side):
        if self.phone_boundary_head is None:
            raise ValueError("Phone-boundary head is not enabled")
        if side not in ("teacher", "student"):
            raise ValueError("Phone-boundary side must be teacher or student")
        if self.phone_boundary_source != "projection":
            raise ValueError("Backbone boundary head requires both audio inputs; use phone_boundary_pair_logits")
        projection = self.base.proj if side == "teacher" else self.base.backbone.audio_input_proj
        frames = torch.as_tensor(features.x, device=self.offset.device, dtype=torch.float32)
        return self.phone_boundary_head(projection(frames))

    def phone_boundary_pair_inputs(self, teacher, student):
        if self.phone_boundary_source == "backbone":
            return self.base.contextual_frames(teacher, student)
        return tuple(projection(torch.as_tensor(
            features.x, device=self.offset.device, dtype=torch.float32,
        )) for projection, features in (
            (self.base.proj, teacher), (self.base.backbone.audio_input_proj, student),
        ))

    def phone_boundary_pair_logits(self, teacher, student):
        if self.phone_boundary_head is None:
            raise ValueError("Phone-boundary head is not enabled")
        return tuple(self.phone_boundary_head(frames)
                     for frames in self.phone_boundary_pair_inputs(teacher, student))

    def phone_type_logits(self, features, side):
        if self.phone_type_head is None:
            raise ValueError("Phone-type head is not enabled")
        if side not in ("teacher", "student"):
            raise ValueError("Phone-type side must be teacher or student")
        projection = self.base.proj if side == "teacher" else self.base.backbone.audio_input_proj
        frames = torch.as_tensor(features.x, device=self.offset.device, dtype=torch.float32)
        return self.phone_type_head(projection(frames))

    def init_v2(self, state):
        self.base.load_small(state)
        if self.features == "dual-cvec":
            self.base.backbone.audio_input_proj.load_state_dict(
                self.base.proj.state_dict()
            )

    def _hybrid_features(self, fa, fb, mel):
        if mel is None:
            raise ValueError("Legacy hybrid checkpoints require student Mel")
        sim, teacher, student = self.base(fa, mel)
        j = (
            np.searchsorted(mel.t, fb.t).clip(1, len(mel.t) - 1)
            if len(mel.t) > 1
            else np.zeros(len(fb.t), dtype=int)
        )
        i = np.maximum(0, j - 1)
        mix = np.clip((fb.t - mel.t[i]) / np.maximum(1e-9, mel.t[j] - mel.t[i]), 0, 1)
        w = torch.as_tensor(mix, device=sim.device, dtype=sim.dtype)
        i = torch.as_tensor(i, device=sim.device)
        j = torch.as_tensor(j, device=sim.device)
        v = sim[:, i] * (1 - w) + sim[:, j] * w
        student = student[i] * (1 - w) + student[j] * w
        return v, teacher, student

    def forward(self, fa, fb, mel=None):
        if self.features == "dual-cvec":
            if mel is not None:
                raise ValueError("dual-cvec does not accept a Mel input")
            v, teacher, student = self.base(fa, fb)
        else:
            v, teacher, student = self._hybrid_features(fa, fb, mel)
        if self.acceleration != "off":
            from .acceleration import fuse, compiled_fuse

            fn = compiled_fuse() if self.acceleration == "triton" else fuse
            evidence = fn(
                torch.as_tensor(fa.x, device=v.device),
                torch.as_tensor(fb.x, device=v.device),
                v,
                teacher,
                student,
                self.prior,
                self.scale,
                self.offset,
            )
            return evidence, (teacher, student), v
        ac = torch.as_tensor(pair_channels(fa, fb)[..., :3].copy(), device=v.device)
        coef = self.prior + self.scale * self.offset.tanh()
        evidence = (
            ac @ coef[:3]
            + coef[3] * (v - v.detach().median())
            + coef[4]
            + 0.65
            * (
                torch.minimum(teacher.sigmoid()[:, None], student.sigmoid()[None, :])
                - 0.5
            )
        )
        return evidence, (teacher, student), v

    def state(self):
        state = {
            "format": DUAL_FORMAT if self.features == "dual-cvec" else FORMAT,
            "base": {
                "format": BASE_FORMAT,
                "cvec_layer": LAYER,
                "trainable": self.base.small_state(),
            },
            "offset": self.offset.detach().cpu(),
        }

        if self.features == "dual-cvec":
            state["student_projection"] = {
                k: v.detach().cpu()
                for k, v in self.base.backbone.audio_input_proj.state_dict().items()
            }
        if self.phone_type_head is not None:
            from .phone_types import VERSION, CLASSES

            state["phone_types"] = {
                "version": VERSION, "classes": list(CLASSES), "weight": self.phone_type_weight,
                "state_dict": {k: v.detach().cpu() for k, v in self.phone_type_head.state_dict().items()},
            }
        if self.phone_boundary_head is not None:
            from .phone_types import BOUNDARY_VERSION

            state["phone_boundaries"] = {
                "version": BOUNDARY_VERSION,
                "architecture": self.phone_boundary_head.architecture,
                "source": self.phone_boundary_source,
                "target_version": self.phone_boundary_target_version,
                "weight": self.phone_boundary_weight,
                "sigma_seconds": 0.02,
                "state_dict": {
                    k: v.detach().cpu() for k, v in self.phone_boundary_head.state_dict().items()
                },
            }
        return state

    def restore(
        self, ck, *, initialize_phone_types=False,
        initialize_phone_boundaries=False, load_phone_types=True,
        load_phone_boundaries=True,
    ):
        if checkpoint_features(ck) != self.features:
            raise ValueError("Checkpoint and model input features differ")
        phone_types = ck.get("phone_types") if load_phone_types else None
        if phone_types is not None:
            from .phone_types import VERSION, CLASSES

            if phone_types["version"] != VERSION or phone_types["classes"] != list(CLASSES):
                raise ValueError("Incompatible phone-type checkpoint")
            weight = self.phone_type_weight if self.phone_type_head is not None else phone_types["weight"]
            self.enable_phone_types(weight)
            self.phone_type_head.load_state_dict(phone_types["state_dict"], strict=True)
        elif self.phone_type_head is not None and not initialize_phone_types:
            raise ValueError("Checkpoint has no phone-type head; explicitly initialize for a new run")
        elif not load_phone_types and self.phone_type_head is not None:
            raise ValueError("Cannot skip phone-type state for an enabled head")
        phone_boundaries = ck.get("phone_boundaries") if load_phone_boundaries else None
        if phone_boundaries is not None:
            from .phone_types import BOUNDARY_VERSION

            if phone_boundaries["version"] != BOUNDARY_VERSION:
                raise ValueError("Incompatible phone-boundary checkpoint")
            weight = (self.phone_boundary_weight if self.phone_boundary_head is not None
                      else phone_boundaries["weight"])
            self.enable_phone_boundaries(weight, phone_boundaries.get("architecture", "conv3"),
                                         phone_boundaries.get("source", "projection"))
            from .phone_types import LEGACY_BOUNDARY_TARGET_VERSION
            self.phone_boundary_target_version = phone_boundaries.get(
                "target_version", LEGACY_BOUNDARY_TARGET_VERSION
            )
            self.phone_boundary_head.load_state_dict(
                phone_boundaries["state_dict"], strict=True
            )
        elif self.phone_boundary_head is not None and not initialize_phone_boundaries:
            raise ValueError(
                "Checkpoint has no phone-boundary head; explicitly initialize for a new run"
            )
        elif not load_phone_boundaries and self.phone_boundary_head is not None:
            raise ValueError("Cannot skip phone-boundary state for an enabled head")
        if self.features == "dual-cvec":
            self.base.backbone.audio_input_proj.load_state_dict(
                ck["student_projection"], strict=True
            )
        self.base.load_small(ck["base"])
        self.offset.data.copy_(ck["offset"])


def rejoin_loss(z, heads, ta, tb, lab, edit):
    """Give extra weight to re-locking on the first surviving sound AFTER a voiced error."""
    if edit is None:
        return z.new_zeros(())
    sr = lab["sample_rate"]
    after = (edit.target.a0 if edit.kind == "extra" else edit.target.a1) / sr
    mapped, ga = correspondence(lab["segments_samples"], ta, sr)
    _, gb = correspondence(lab["segments_samples"], tb, sr, True)
    rows = np.flatnonzero((ta >= after) & (ta < after + 0.35) & (ga >= 0))
    if not len(rows):
        return z.new_zeros(())
    rows = rows[(ta[rows] <= ta[rows[0]] + 0.15) & (ga[rows] == ga[rows[0]])]
    delta = tb[None, :] - mapped[rows, None]
    eligible = (ga[rows, None] == gb[None, :]) & (np.abs(delta) <= 0.055)
    keep = eligible.any(1)
    rows = rows[keep]
    eligible = eligible[keep]
    delta = delta[keep]
    if not len(rows):
        return z.new_zeros(())
    i = torch.as_tensor(rows, device=z.device)
    j = torch.as_tensor(
        np.where(eligible, np.abs(delta), np.inf).argmin(1), device=z.device
    )
    kernel = torch.as_tensor(
        -0.5 * (delta / 0.020) ** 2, device=z.device, dtype=torch.float32
    )
    mask = torch.as_tensor(eligible, device=z.device)
    y = kernel.masked_fill(~mask, -torch.inf).softmax(1)
    # Wrong-word columns remain competitors, but can never be positives across a gap.
    known = torch.as_tensor(gb != -2, device=z.device)
    loc = -(y[:, known] * F.log_softmax(z[i][:, known], dim=1)).sum(1).mean()
    return loc + 0.25 * (
        F.softplus(-heads[0][i]).mean() + F.softplus(-heads[1][j]).mean()
    )


def training_loss(model, fa, fb, mel, labels, edit=None):
    z, heads, v = model(fa, fb, mel)
    teacher, student = heads
    losses = []
    for lab in labels:
        align_loss, _ = supervision_loss(
            (v, teacher, student), fa.t, fb.t, lab, collect_metrics=False
        )
        segments = lab["segments_samples"]
        sr = lab["sample_rate"]
        a, ga = correspondence(segments, fa.t, sr)
        _, gb = correspondence(segments, fb.t, sr, True)
        # Matched anchors are positive; voiced material explicitly without a partner is a hard negative.
        keep = np.flatnonzero(ga >= 0)
        jj = np.abs(a[keep, None] - fb.t[None, :]).argmin(1)
        good = ga[keep] == gb[jj]
        ii = keep[good]
        jj = jj[good]
        dev = z.device
        positive = z[torch.as_tensor(ii, device=dev), torch.as_tensor(jj, device=dev)]
        terms = [F.softplus(-positive).mean()] if len(ii) else []
        for scores, query_groups, candidate_groups in ((z, ga, gb), (z.T, gb, ga)):
            negatives = np.flatnonzero(query_groups == -1)
            known = np.flatnonzero(candidate_groups != -2)
            if len(negatives) and len(known):
                vals = scores[torch.as_tensor(negatives[:, None], device=dev),
                              torch.as_tensor(known, device=dev)]
                terms.append(F.softplus(vals.amax(-1)).mean())
        if not terms:
            raise ValueError("Empty edit supervision")
        losses.append(
            align_loss
            + 0.30 * torch.stack(terms).mean()
            + 0.25 * rejoin_loss(z, heads, fa.t, fb.t, lab, edit)
        )
    # For two identical repetitions either complete correspondence is acceptable, not their average.
    loss = torch.stack(losses).min() + 0.01 * model.offset.square().mean()
    typed_labels = [lab for lab in labels if "phone_type_intervals_samples" in lab]
    if model.phone_type_head is not None and typed_labels:
        from .phone_types import classification_loss, frame_targets

        auxiliary = []
        for side, features in (("teacher", fa), ("student", fb)):
            logits = model.phone_type_logits(features, side)
            for lab in typed_labels:
                targets = frame_targets(
                    features.t, lab["phone_type_intervals_samples"][side], lab["sample_rate"]
                )
                auxiliary.append(classification_loss(logits, targets))
        loss = loss + model.phone_type_weight * torch.stack(auxiliary).mean()
    boundary_labels = [
        lab for lab in labels if "phone_boundary_intervals_samples" in lab
    ]
    if model.phone_boundary_head is not None and boundary_labels:
        from .phone_types import phone_boundary_loss, phone_boundary_targets

        auxiliary = []
        pair_logits = model.phone_boundary_pair_logits(fa, fb)
        for (side, features), logits in zip((("teacher", fa), ("student", fb)), pair_logits):
            for lab in boundary_labels:
                targets = phone_boundary_targets(
                    features.t,
                    lab["phone_boundary_intervals_samples"][side],
                    lab["sample_rate"],
                    version=model.phone_boundary_target_version,
                )
                auxiliary.append(phone_boundary_loss(logits, targets))
        loss = loss + model.phone_boundary_weight * torch.stack(auxiliary).mean()
    return loss


@dataclass
class Encoded:
    cvec: object
    mel: object = None


class Runtime:
    def __init__(
        self,
        device="cpu",
        model=None,
        *,
        acceleration="off",
        teacher_cache=False,
        cache_dir=None,
        decoder="affine",
        duration_costs=None,
        duration_maximum_stretch=4.0,
        boundary_guidance_weight=0.0,
    ):
        if decoder not in ("affine", "duration"):
            raise ValueError(f"Unknown audio decoder: {decoder}")
        self.decoder = decoder
        self.duration_costs = duration_costs
        self.duration_maximum_stretch = duration_maximum_stretch
        if (not np.isfinite(boundary_guidance_weight)
                or not 0 <= boundary_guidance_weight <= 2):
            raise ValueError("Boundary guidance weight must be in [0, 2]")
        if boundary_guidance_weight > 0 and decoder != "affine":
            raise ValueError("Boundary guidance currently requires the affine decoder")
        if boundary_guidance_weight > 0 and (
            model is None or model.phone_boundary_head is None
        ):
            raise ValueError("Boundary guidance requires a checkpoint with a trained boundary head")
        self.boundary_guidance_weight = float(boundary_guidance_weight)
        self.fs = Features(device=device, cache=teacher_cache, cache_dir=cache_dir)
        self.model = model
        self.device_features = acceleration != "off" and model is not None
        if model is not None:
            from .acceleration import configure

            configure(model, acceleration)

    def teacher(self, ref):
        # Only unchanged reference recordings use the on-disk cache, never augmented student audio.
        return self.fs.get(ref, "cvec", device_output=self.device_features)

    def encode(self, w, student):
        if self.device_features:
            from .features import Feat, SR, extent

            def resident(kind):
                x, t = self.fs.extract(w, kind, device_output=True)
                # Keep the original cache/feature precision convention exactly.
                return Feat(x.to(torch.float16).float(), t, len(w) / SR, extent(w))

            return Encoded(
                resident("cvec"),
                resident("mel")
                if student
                and self.model is not None
                and self.model.features == "hybrid"
                else None,
            )
        return Encoded(
            feature(self.fs, w, "cvec"),
            feature(self.fs, w, "mel")
            if student and self.model is not None and self.model.features == "hybrid"
            else None,
        )

    @torch.no_grad()
    def align(self, teacher, student):
        a, b = teacher.cvec, student.cvec
        if self.model is None:
            from .partial_audio import scores

            z = scores(pair_channels(a, b))
            heads = None
        else:
            result, support, _ = self.model(a, b, student.mel)
            z = result.cpu().numpy()
            heads = tuple(head.cpu().numpy() for head in support)
        # Remove all-silent borders before the DP without concatenating across any INTERNAL gap.
        ia = np.flatnonzero((a.t >= a.active[0]) & (a.t < a.active[1]))
        ib = np.flatnonzero((b.t >= b.active[0]) & (b.t < b.active[1]))
        if not len(ia) or not len(ib):
            from .partial_audio import Axis

            def empty(t):
                return Axis(
                    t,
                    np.full(len(t), np.nan),
                    np.zeros(len(t), np.uint8),
                    np.zeros(len(t)),
                    np.full(len(t), -1),
                    decoder=self.decoder,
                )

            return empty(a.t), empty(b.t)
        if self.decoder == "duration":
            from .duration_decode import DurationCosts, decode_duration

            return decode_duration(
                z[np.ix_(ia, ib)], a.t[ia], b.t[ib],
                costs=self.duration_costs or DurationCosts(),
                maximum_stretch=self.duration_maximum_stretch,
                support=(heads[0][ia], heads[1][ib]) if heads is not None else None,
            )
        boundary_prior = None
        if self.boundary_guidance_weight > 0:
            from .phone_types import boundary_pair_prior

            teacher_logits, student_logits = self.model.phone_boundary_pair_logits(a, b)
            teacher_boundaries = teacher_logits.sigmoid().cpu().numpy()
            student_boundaries = student_logits.sigmoid().cpu().numpy()
            full_prior = boundary_pair_prior(
                teacher_boundaries, student_boundaries, self.boundary_guidance_weight
            )
            boundary_prior = full_prior[np.ix_(ia, ib)]
        axes = decode(
            z[np.ix_(ia, ib)], a.t[ia], b.t[ib], boundary_prior=boundary_prior
        )
        if self.boundary_guidance_weight > 0:
            for axis in axes:
                axis.decoder = "affine+boundary"
        return axes


def intervals(axis):
    step = float(np.median(np.diff(axis.t))) if len(axis.t) > 1 else 0.02
    out = []
    for ix in np.split(
        np.arange(len(axis.t)),
        np.flatnonzero(np.diff(axis.status.astype(int)) != 0) + 1,
    ):
        if len(ix) and axis.status[ix[0]] != 1:
            out.append(
                {
                    "start_s": max(0.0, float(axis.t[ix[0]] - step / 2)),
                    "end_s": float(axis.t[ix[-1]] + step / 2),
                    "state": "unmatched" if axis.status[ix[0]] == 0 else "uncertain",
                }
            )
    return out
