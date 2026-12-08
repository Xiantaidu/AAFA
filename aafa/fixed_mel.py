"""AAFA-owned fixed 48 kHz Mel extractor for legacy checkpoints."""

import librosa
import torch
from torch import nn
from torch.nn import functional as F


class FixedLegacyMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_fft = 2048
        self.win_size = 2048
        self.hop_length = 480
        self.clip_val = 1e-5
        basis = librosa.filters.mel(
            sr=48000, n_fft=self.n_fft, n_mels=80, fmin=0, fmax=8000
        )
        self.register_buffer("mel_basis", torch.from_numpy(basis).float(), persistent=False)
        self.register_buffer("window", torch.hann_window(self.win_size), persistent=False)

    def forward(self, y):
        # AAFA uses only the upstream forward's default (unshifted, non-export) path.
        extra = self.win_size - self.hop_length
        padded = F.pad(y, (extra // 2, (extra + 1) // 2), mode="reflect")
        mag = torch.stft(
            padded,
            self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_size,
            window=self.window,
            center=False,
            normalized=False,
            onesided=True,
            return_complex=True,
        ).abs()
        return torch.log(torch.clamp(self.mel_basis @ mag, min=self.clip_val))
