"""Voiced edit supervision. Boundaries/inventories below are for data generation and scoring only."""

from dataclasses import dataclass
import numpy as np

KINDS = ("clean", "extra", "missing", "repeat", "replace")
VOWELS = {"a", "i", "u", "e", "o"}


@dataclass(frozen=True)
class Unit:
    name: str
    a0: int
    a1: int
    b0: int
    b1: int


def units_from_phones(phones, sr):
    """One or two vowel-bearing phonetic groups, not claimed to be semantic word labels."""
    atoms = []
    window = []
    for ph in phones:
        if window and (
            ph[1] - window[-1][2] > 0.075 * sr or ph[3] - window[-1][4] > 0.075 * sr
        ):
            window = []
        window.append(ph)
        if ph[0] in VOWELS:
            atoms.append(
                Unit(
                    " ".join(x[0] for x in window),
                    window[0][1],
                    ph[2],
                    window[0][3],
                    ph[4],
                )
            )
            window = []
    return atoms + [
        Unit(x.name + " " + y.name, x.a0, y.a1, x.b0, y.b1)
        for x, y in zip(atoms, atoms[1:])
        if max(y.b0 - x.b1, y.a0 - x.a1) < 0.075 * sr
    ]


def choose_units(w, units, sr, rng):
    eligible = [
        u
        for u in units
        if 0.18 * sr <= min(u.b1 - u.b0, u.a1 - u.a0)
        and max(u.b1 - u.b0, u.a1 - u.a0) < 0.9 * sr
        and u.b0 > 0.45 * sr
        and u.b1 < len(w) - 0.55 * sr
        and np.mean(w[u.b0 : u.b1] ** 2) > 1e-5
    ]
    for ix in rng.permutation(len(eligible)):
        target = eligible[ix]
        donors = [
            v
            for v in eligible
            if (v.b1 + 0.07 * sr < target.b0 or target.b1 + 0.07 * sr < v.b0)
            and v.name != target.name
            and v.name not in target.name
            and target.name not in v.name
        ]
        if donors:
            return target, donors[rng.integers(len(donors))]
    return None


@dataclass(frozen=True)
class Edit:
    kind: str
    target: Unit
    cut0: int
    cut1: int
    put: int
    sr: int

    def warp_anchors(self, anchors):
        x = np.asarray(anchors, dtype=float).reshape(-1, 2).copy()
        t = x[:, 1] * self.sr
        keep = (t < self.cut0 - 0.5) | (t > self.cut1 + 0.5)
        x[t > self.cut1 + 0.5, 1] += (self.put - self.cut1 + self.cut0) / self.sr
        if self.kind == "repeat":
            keep &= (t < self.target.b0 - 0.5) | (t > self.target.b1 + 0.5)
        return x[keep]


def edit_wave(w, target, donor, kind, sr):
    if kind not in KINDS[1:]:
        raise ValueError(kind)
    left = target.b1 if kind == "repeat" else target.b0
    r = target.b1 if kind in ("missing", "replace") else left
    if kind == "repeat":
        patch = w[target.b0 : target.b1].copy()
    elif kind in ("extra", "replace"):
        patch = w[donor.b0 : donor.b1].copy()
    else:
        patch = w[:0].copy()
    # Only edit the inserted audio for a short splice ramp; retained words are byte-for-byte unchanged.
    fade = min(len(patch) // 2, round(0.003 * sr))
    if fade:
        h = np.linspace(0, 1, fade, dtype=np.float32)
        patch[:fade] = w[left - 1] * (1 - h) + patch[:fade] * h
        patch[-fade:] = patch[-fade:] * (1 - h) + w[r] * h
    return np.concatenate((w[:left], patch, w[r:])), Edit(
        kind, target, left, r, len(patch), sr
    )


def compose(segments, left, r, put):
    """Compose a single student edit with a pre-existing monotone A→B relation including real rests."""
    out = []
    a = b = 0
    inserted = False

    def push(k, da, db, index):
        nonlocal a, b
        if da or db:
            out.append([k, a, a + da, b, b + db, index])
            a += da
            b += db

    for kind, s, e, u, v, index in segments:
        cuts = sorted({u, v} | {q for q in (left, r) if u < q < v})
        if u == v:
            cuts = [u, v]
        for q, z in zip(cuts, cuts[1:]):
            if not inserted and q >= left:
                push("voiced_student_only", 0, put, -1)
                inserted = True
            if u == v:
                da = e - s
            else:
                da = round((z - u) * (e - s) / (v - u)) - round(
                    (q - u) * (e - s) / (v - u)
                )
            if z > q and left <= q and z <= r:
                push("voiced_teacher_only", da, 0, -1)
            else:
                push(kind, da, z - q, index)
    if not inserted:
        push("voiced_student_only", 0, put, -1)
    if a != segments[-1][2] or b != segments[-1][4] + put - (r - left):
        raise ValueError("Bad edit composition")
    return out


def alternate_labels(lab, edit):
    cuts = [(edit.cut0, edit.cut1)]
    if edit.kind == "repeat":
        cuts.append((edit.target.b0, edit.target.b0))
    return [
        {
            "sample_rate": lab["sample_rate"],
            "segments_samples": compose(lab["segments_samples"], left, r, edit.put),
        }
        for left, r in cuts
    ]
