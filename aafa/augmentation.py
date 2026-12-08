"""Training-only, length-preserving student vocal augmentation in labelled vowel interiors."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

VOWELS = {"a", "i", "u", "e", "o", "vowel"}


def student_augment(w, sr, phones, rng, *, pure_gap=False, enabled=True):
    if pure_gap or not enabled or rng.random() < 0.30:
        return w, ("clean",)
    guard = round(0.018 * sr)
    cores = [
        (s + guard, e - guard)
        for q, _, _, s, e in phones
        if q in VOWELS and e - s >= 0.11 * sr
    ]
    if not cores:
        return w, ("clean",)
    # Preserve A, consonants, breaths, boundary guards, and all rests exactly.
    altered = w.copy()
    tags = []
    do_pitch = rng.random() < 0.55
    if do_pitch:
        import librosa

        semitones = int(rng.choice([-5, -3, -2, 2, 3, 5]))
        shift = librosa.effects.pitch_shift(
            w, sr=sr, n_steps=semitones, n_fft=2048, hop_length=256
        )
        assert shift.shape == w.shape
        if rng.random() < 0.5:
            first = int(rng.integers(len(cores)))
            affected = range(first, min(len(cores), first + int(rng.integers(1, 4))))
            tags.append("local_wrong_note")
        else:
            affected = range(len(cores))
            tags.append("register_shift")
        for i in affected:
            s, e = cores[i]
            altered[s:e] = shift[s:e]
    if rng.random() < 0.65:
        low = sosfiltfilt(
            butter(2, float(rng.uniform(700, 1800)), fs=sr, output="sos"), altered
        )
        tilt = float(rng.uniform(-3, 3))
        altered = (
            low * 10 ** (-tilt / 40) + (altered - low) * 10 ** (tilt / 40)
        ).astype("float32")
        tags.append("tone")
    if not tags or rng.random() < 0.8:
        altered *= 10 ** (float(rng.uniform(-4, 4)) / 20)
        tags.append("level")
    y = w.copy()
    for s, e in cores:
        src = w[s:e]
        v = altered[s:e]
        f = min(round(0.012 * sr), (e - s) // 3)
        blend = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, f, dtype="float32"))
        v = np.clip(v, -0.995, 0.995).copy()
        v[:f] = src[:f] + blend * (v[:f] - src[:f])
        v[-f:] = src[-f:] + blend[::-1] * (v[-f:] - src[-f:])
        y[s:e] = v
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite augmentation")
    return y, tuple(tags)
