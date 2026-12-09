"""Audio-only feature extraction. Derived caches and upstream model remain separate."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import tempfile
import numpy as np
import soundfile as sf
import soxr
import torch
from .dataset import ROOT, OUT
from .weights import WEIGHTS, SHA, digest

SR = 48000
LAYER = 9
VERSION = "v1-48k-cv9-rms40"
def read(path, crop=None):
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        lo, hi = (
            (0, len(f))
            if crop is None
            else (max(0, round(crop[0] * sr)), min(len(f), round(crop[1] * sr)))
        )
        if hi <= lo or (hi - lo) / sr > 40:
            raise ValueError("Expected a nonempty cut phrase of at most 40 seconds")
        f.seek(lo)
        w = f.read(hi - lo, dtype="float32", always_2d=True).mean(1)
    if not np.isfinite(w).all():
        raise ValueError("Non-finite audio")
    return w if sr == SR else soxr.resample(w, sr, SR).astype("float32")


def extent(w):
    h = SR // 100
    p = np.pad(w, (0, (-len(w)) % h)).reshape(-1, h)
    power = (p * p).mean(1)
    active = np.flatnonzero(power > max(1e-9, power.max() * 1e-4))
    if not len(active):
        return (0.0, 0.0)
    return (active[0] / 100, min(len(w) / SR, (active[-1] + 1) / 100))


def feature(fs, waveform, kind):
    """Extract one waveform feature using the checkpoint's saved precision convention."""
    x, times = fs.extract(waveform, kind)
    return Feat(
        x.astype("float16").astype("float32"),
        times,
        len(waveform) / SR,
        extent(waveform),
    )


def transform(w, variant):
    if variant == "orig":
        return w, None
    import librosa

    if variant == "p5":
        x = librosa.effects.pitch_shift(w, sr=SR, n_steps=5, n_fft=2048, hop_length=480)
        assert len(x) == len(w)
        return x, None
    if not variant.startswith("warp:"):
        raise ValueError(variant)
    rng = np.random.default_rng(int(variant.split(":")[1]))
    a = np.rint(np.array([0, 0.32, 0.68, 1]) * len(w)).astype(int)
    rates = rng.uniform(0.70, 1.32, 3)
    sizes = np.maximum(1, np.rint(np.diff(a) * rates).astype(int))
    b = np.r_[0, np.cumsum(sizes)]
    pieces = []
    for left, right, n in zip(a, a[1:], sizes):
        x = librosa.effects.time_stretch(
            w[left:right], rate=(right - left) / n, n_fft=1024, hop_length=240
        )
        x = librosa.util.fix_length(x, size=n)
        fade = min(192, n // 2)
        x[:fade] *= np.linspace(0, 1, fade)
        x[-fade:] *= np.linspace(1, 0, fade)
        pieces.append(x)
    return np.concatenate(pieces), np.array([a, b], dtype=float).T / SR


@dataclass
class Feat:
    x: np.ndarray | torch.Tensor
    t: np.ndarray
    duration: float
    active: tuple
    knots: object = None


class Features:
    def __init__(self, device=None, cache=True, cache_dir=None, *, cvec_prefix=True):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.cache = cache
        self.cache_dir = Path(cache_dir) if cache_dir else OUT / "cache"
        self.cache_hits = 0
        self.cache_misses = 0
        self.cvec_prefix = cvec_prefix
        self.cv = None
        self.mel = None

    def cvec(self):
        if self.cv is None:
            from transformers import HubertConfig, HubertModel

            p = WEIGHTS / "pytorch_model.bin"
            if not p.is_file():
                raise FileNotFoundError(
                    "Run python -m aafa.weights before using ContentVec"
                )
            if digest(p) != SHA:
                raise ValueError("ContentVec digest mismatch")
            model = HubertModel(
                HubertConfig.from_pretrained(str(WEIGHTS), local_files_only=True)
            )
            sd = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
            for key in ("final_proj.weight", "final_proj.bias"):
                sd.pop(key)
            model.load_state_dict(sd, strict=True)
            if self.cvec_prefix:
                # This checkpoint applies layer_norm BEFORE the encoder stack. Its
                # hidden_states[9] is exactly the output of layers[:9]; layers 10-12
                # cannot change it. Do not apply this shortcut to post-normalized encoders.
                if model.config.do_stable_layer_norm or not 0 < LAYER <= len(
                    model.encoder.layers
                ):
                    raise ValueError(
                        "ContentVec architecture does not support the exact prefix shortcut"
                    )
                model.encoder.layers = model.encoder.layers[:LAYER]
            self.cv = model.to(self.device).eval().requires_grad_(False)
        return self.cv

    @torch.no_grad()
    def extract(self, w, kind, *, device_output=False):
        if kind == "mel":
            from .fixed_mel import FixedLegacyMel

            if self.mel is None:
                self.mel = FixedLegacyMel().to(self.device).eval()
            x = self.mel(
                torch.from_numpy(np.pad(w, (0, max(0, 2048 - len(w))))).to(self.device)[
                    None
                ]
            )[0].T
            off, step = 0.005, 0.01
        elif kind == "cvec":
            v = soxr.resample(w, SR, 16000)
            v = np.pad(v, (0, max(0, 400 - len(v))))
            wav = torch.from_numpy(v).to(self.device)[None]
            cv = self.cvec()
            if self.cvec_prefix:
                x = cv(wav, output_hidden_states=False).last_hidden_state[0]
            else:
                x = cv(wav, output_hidden_states=True).hidden_states[LAYER][0]
            off, step = 399 / 32000, 0.02
        else:
            raise ValueError(kind)
        n = max(1, min(len(x), int(np.ceil((len(w) / SR - off) / step))))
        x = x[:n] if device_output else x[:n].cpu().numpy()
        return x, np.minimum(off + step * np.arange(n), len(w) / SR)

    def get(self, ref, kind, variant="orig", *, device_output=False):
        p = Path(ref["path"])
        crop = ref.get("crop")
        st = p.stat()
        tag = json.dumps(
            [
                VERSION,
                SHA if kind == "cvec" else None,
                LAYER if kind == "cvec" else None,
                str(p.resolve()),
                st.st_mtime_ns,
                st.st_size,
                crop,
                kind,
                variant,
            ]
        )
        key = hashlib.sha256(tag.encode()).hexdigest()
        file = self.cache_dir / key[:2] / (key + ".npz")
        if self.cache and file.is_file():
            with np.load(file, allow_pickle=False) as d:
                self.cache_hits += 1
                x = d["x"].astype("float32")
                return Feat(
                    torch.from_numpy(x).to(self.device) if device_output else x,
                    d["t"],
                    float(d["duration"]),
                    tuple(d["active"]),
                    d["knots"] if len(d["knots"]) else None,
                )
        self.cache_misses += 1
        w, knots = transform(read(p, crop), variant)
        x, t = self.extract(w, kind)
        f = Feat(
            x.astype("float16").astype("float32"), t, len(w) / SR, extent(w), knots
        )
        if self.cache:
            file.parent.mkdir(parents=True, exist_ok=True)
            # Distinct temporary paths allow independent benchmark/train processes to share the cache.
            with tempfile.NamedTemporaryFile(
                dir=file.parent, suffix=".npz", delete=False
            ) as handle:
                tmp = Path(handle.name)
                np.savez(
                    handle,
                    x=f.x.astype("float16"),
                    t=t,
                    duration=f.duration,
                    active=f.active,
                    knots=[] if knots is None else knots,
                )
            try:
                tmp.replace(file)
            finally:
                tmp.unlink(missing_ok=True)
        if device_output:
            f.x = torch.from_numpy(f.x).to(self.device)
        return f
