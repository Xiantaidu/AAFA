"""Generate paired 120-BPM pinyin-lyric MIDI phrases from a Chinese text corpus."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import struct
import tempfile

import mido
import numpy as np
from opencc import OpenCC
from pypinyin import Style, lazy_pinyin
from tqdm import tqdm

from .dataset import ROOT

TEMPO = 500_000
TICKS_PER_BEAT = 480
TICKS_PER_SIXTEENTH = TICKS_PER_BEAT // 4
VARIANT_TICK_UNIT = TICKS_PER_BEAT // 32
BAR_TICKS = 4 * TICKS_PER_BEAT
SEGMENT_GAP_TICKS = TICKS_PER_BEAT
HAN_RUN = re.compile(r"[\u4e00-\u9fff]+")
PITCHES_C_MAJOR_PENTATONIC = np.asarray(
    [48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72], dtype=np.int16
)
VARIANT_NOTE_STRETCH_RANGE = (0.6, 1.4)
VARIANT_PITCH_OFFSET_SEMITONES = (-6, 6)
VARIANT_PITCH_RANGE_MIDI = (48, 72)  # C3-C5, a common two-octave singing range.
DEFAULT_OUTPUT = ROOT / "dataset" / "pinyin_midi_v1"
PINYIN_DICTIONARY = Path(__file__).parent / "resources" / "zh-pinyin-lite.txt"


@dataclass(frozen=True)
class Phrase:
    syllables: tuple[str, ...]
    note_lyrics: tuple[str, ...]
    pitches: tuple[int, ...]
    durations: tuple[int, ...]
    rests: tuple[int, ...]
    total_ticks: int
    bars: int
    source_char_range: tuple[int, int]
    turn_symbol: str
    turn_count: int


def read_text(path: Path) -> str:
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode the text corpus as UTF-8 or GB18030: {path}")


def valid_pinyin():
    lines = PINYIN_DICTIONARY.read_text(encoding="utf-8-sig").splitlines()
    return {
        line.split("\t", 1)[0].strip().lower()
        for line in lines
        if "\t" in line and line.split("\t", 1)[0].strip().isalpha()
    }


def pinyin_runs(text: str) -> list[tuple[int, tuple[str, ...]]]:
    allowed = valid_pinyin()
    runs = []
    simplified_text = OpenCC("t2s").convert(text)
    for match in HAN_RUN.finditer(simplified_text):
        converted = lazy_pinyin(
            match.group(), style=Style.NORMAL, strict=False, errors=lambda _: []
        )
        if len(converted) != len(match.group()):
            raise ValueError(
                f"Pinyin conversion returned {len(converted)} syllables for "
                f"{len(match.group())} simplified Chinese characters."
            )
        syllables = tuple(value.lower() for value in converted)
        unsupported = sorted(set(syllables) - allowed)
        if unsupported:
            raise ValueError(
                "Generated pinyin is absent from the AAFA pinyin inventory: "
                + ", ".join(unsupported)
            )
        if syllables:
            runs.append((match.start(), syllables))
    if not runs:
        raise ValueError(
            "The text contains no Chinese syllables supported by the local pinyin dictionary."
        )
    return runs


def choose_lyrics(runs, count, rng):
    candidates = [run for run in runs if len(run[1]) >= count]
    if not candidates:
        raise ValueError(
            f"No uninterrupted Chinese text run has {count} supported syllables. "
            "Use a larger corpus or reduce the requested phrase length."
        )
    start_char, run = candidates[int(rng.integers(len(candidates)))]
    start = int(rng.integers(len(run) - count + 1))
    return tuple(run[start : start + count]), (
        start_char + start,
        start_char + start + count,
    )


def allocate_note_units(note_count, available_units, rng):
    if note_count * 2 > available_units or note_count * 12 < available_units:
        raise ValueError("The chosen note count cannot fit the phrase duration.")
    units = np.full(note_count, 2, dtype=np.int16)
    remaining = available_units - 2 * note_count
    weights = rng.lognormal(mean=0.0, sigma=0.28, size=note_count)
    while remaining:
        eligible = np.flatnonzero(units < 12)
        if not len(eligible):
            raise ValueError("Unable to distribute the phrase beat count.")
        probabilities = weights[eligible] / weights[eligible].sum()
        index = int(rng.choice(eligible, p=probabilities))
        units[index] += 1
        remaining -= 1
    return tuple(int(v * TICKS_PER_SIXTEENTH) for v in units)


def melody(note_count, rng):
    degree = int(rng.integers(2, 8))
    result = []
    steps = np.asarray([-2, -1, 0, 1, 2])
    probabilities = np.asarray([0.08, 0.24, 0.36, 0.24, 0.08])
    for _ in range(note_count):
        result.append(int(PITCHES_C_MAJOR_PENTATONIC[degree]))
        degree = int(np.clip(degree + rng.choice(steps, p=probabilities), 0, 9))
    return tuple(result)


def neighboring_pitch(pitch, rng):
    pitch_index = int(np.flatnonzero(PITCHES_C_MAJOR_PENTATONIC == pitch)[0])
    direction = int(rng.choice([-1, 1]))
    neighbor_index = int(
        np.clip(pitch_index + direction, 0, len(PITCHES_C_MAJOR_PENTATONIC) - 1)
    )
    if neighbor_index == pitch_index:
        neighbor_index = pitch_index - direction
    return int(PITCHES_C_MAJOR_PENTATONIC[neighbor_index])


def add_turns(syllables, pitches, durations, rests, turn_ratio, turn_symbol, rng):
    """Split selected syllable notes into short, connected melodic turns."""
    if not 0 <= turn_ratio <= 0.5:
        raise ValueError("Turn ratio must be between 0 and 0.5")
    turn_count = min(
        len(syllables),
        int(math.floor(len(syllables) * turn_ratio / (1 - turn_ratio) + 0.5)),
    )
    turn_indices = (
        {
            int(index)
            for index in rng.choice(len(syllables), size=turn_count, replace=False)
        }
        if turn_count
        else set()
    )

    note_lyrics = []
    note_pitches = []
    note_durations = []
    note_rests = []
    for index, (lyric, pitch, duration, rest) in enumerate(
        zip(syllables, pitches, durations, rests, strict=True)
    ):
        if index not in turn_indices:
            note_lyrics.append(lyric)
            note_pitches.append(pitch)
            note_durations.append(duration)
            note_rests.append(rest)
            continue

        units = duration // TICKS_PER_SIXTEENTH
        first_units = int(rng.integers(1, units))
        note_lyrics.extend((lyric, turn_symbol))
        note_pitches.extend((pitch, neighboring_pitch(pitch, rng)))
        note_durations.extend((
            first_units * TICKS_PER_SIXTEENTH,
            (units - first_units) * TICKS_PER_SIXTEENTH,
        ))
        note_rests.extend((0, rest))

    return (
        tuple(note_lyrics),
        tuple(note_pitches),
        tuple(note_durations),
        tuple(note_rests),
        turn_count,
    )


def phrase_shape(min_seconds, max_seconds, rng):
    # Keep even extreme per-note stretches inside the requested phrase bounds.
    minimum_bars = math.ceil(min_seconds / (2 * VARIANT_NOTE_STRETCH_RANGE[0]))
    maximum_bars = math.floor(max_seconds / (2 * VARIANT_NOTE_STRETCH_RANGE[1]))
    if minimum_bars > maximum_bars:
        raise ValueError(
            "Duration range is too narrow for the bounded MIDI time-stretch."
        )
    bars = int(rng.integers(minimum_bars, maximum_bars + 1))
    total_units = bars * 16  # Sixteenth-note units in 4/4 at 120 BPM.
    note_count = int(np.clip(round(bars * rng.uniform(3.0, 4.5)), 10, 36))
    rest_count = min(max(1, bars // 2), max(1, note_count // 5))
    boundaries = np.arange(3, note_count - 2)
    if len(boundaries) < rest_count:
        rest_count = len(boundaries)
    rest_positions = set(
        int(v) for v in rng.choice(boundaries, size=rest_count, replace=False)
    )
    rests = tuple(
        int(rng.integers(1, 4)) if i in rest_positions else 0 for i in range(note_count)
    )
    # Leave a short trailing segment boundary. The MIDI itself ends at an exact bar.
    rests = rests[:-1] + (int(rng.integers(2, 5)),)
    available = total_units - sum(rests)
    if not note_count * 2 <= available <= note_count * 12:
        raise ValueError(
            "Could not create a 5-20 second phrase with the selected lyric density."
        )
    return (
        bars,
        note_count,
        tuple(v * TICKS_PER_SIXTEENTH for v in rests),
        allocate_note_units(note_count, available, rng),
    )


def make_phrase(
    runs, min_seconds, max_seconds, rng, turn_ratio=0.15, turn_symbol="-"
):
    bars, note_count, rests, durations = phrase_shape(min_seconds, max_seconds, rng)
    lyrics, character_range = choose_lyrics(runs, note_count, rng)
    pitches = melody(note_count, rng)
    note_lyrics, pitches, durations, rests, turn_count = add_turns(
        lyrics, pitches, durations, rests, turn_ratio, turn_symbol, rng
    )
    total = bars * BAR_TICKS
    duration_seconds = total * TEMPO / 1_000_000 / TICKS_PER_BEAT
    if not min_seconds <= duration_seconds <= max_seconds:
        raise ValueError(
            f"Generated MIDI phrase outside duration limits: {duration_seconds:.3f}s"
        )
    return Phrase(
        lyrics,
        note_lyrics,
        pitches,
        durations,
        rests,
        total,
        bars,
        character_range,
        turn_symbol,
        turn_count,
    )


def make_variant(base: Phrase, rng, min_seconds, max_seconds):
    minimum_pitch_offset, maximum_pitch_offset = VARIANT_PITCH_OFFSET_SEMITONES
    minimum_pitch, maximum_pitch = VARIANT_PITCH_RANGE_MIDI
    pitches = tuple(
        int(np.clip(pitch + offset, minimum_pitch, maximum_pitch))
        for pitch, offset in zip(
            base.pitches,
            rng.integers(
                minimum_pitch_offset,
                maximum_pitch_offset + 1,
                size=len(base.pitches),
            ),
            strict=True,
        )
    )
    note_units = []
    for ticks in base.durations:
        stretch = float(rng.uniform(*VARIANT_NOTE_STRETCH_RANGE))
        note_units.append(
            max(1, round(ticks / VARIANT_TICK_UNIT * stretch))
        )
    rest_units = []
    for ticks in base.rests:
        stretch = float(rng.uniform(*VARIANT_NOTE_STRETCH_RANGE))
        rest_units.append(
            max(1, round(ticks / VARIANT_TICK_UNIT * stretch))
            if ticks
            else 0
        )

    seconds_per_unit = VARIANT_TICK_UNIT * TEMPO / 1_000_000 / TICKS_PER_BEAT
    minimum_units = math.ceil(min_seconds / seconds_per_unit)
    maximum_units = math.floor(max_seconds / seconds_per_unit)
    total_units = sum(note_units) + sum(rest_units)
    while total_units < minimum_units:
        note_units[int(rng.integers(len(note_units)))] += 1
        total_units += 1
    while total_units > maximum_units:
        eligible = np.flatnonzero(np.asarray(note_units) > 1)
        if not len(eligible):
            raise ValueError("Cannot shorten the variant to the requested duration.")
        note_index = int(rng.choice(eligible))
        note_units[note_index] -= 1
        total_units -= 1

    durations = tuple(units * VARIANT_TICK_UNIT for units in note_units)
    rests = tuple(units * VARIANT_TICK_UNIT for units in rest_units)
    total = total_units * VARIANT_TICK_UNIT
    seconds = total * TEMPO / 1_000_000 / TICKS_PER_BEAT
    if not min_seconds <= seconds <= max_seconds:
        raise ValueError(f"Generated variant outside duration limits: {seconds:.3f}s")
    return Phrase(
        base.syllables,
        base.note_lyrics,
        pitches,
        durations,
        rests,
        total,
        max(1, round(total / BAR_TICKS)),
        base.source_char_range,
        base.turn_symbol,
        base.turn_count,
    )


def build_events(phrase: Phrase, pair_number: int, label: str):
    conductor = [
        (0, 0, mido.MetaMessage("track_name", name="Conductor", time=0)),
        (0, 1, mido.MetaMessage("set_tempo", tempo=TEMPO, time=0)),
        (0, 2, mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0)),
        (0, 3, mido.MetaMessage("key_signature", key="C", time=0)),
        (
            0,
            4,
            mido.MetaMessage("marker", text=f"PAIR_{pair_number:06d}_{label}", time=0),
        ),
        (0, 5, mido.MetaMessage("marker", text="CUT_START", time=0)),
    ]
    for bar in range(1, math.ceil(phrase.total_ticks / BAR_TICKS)):
        tick = bar * BAR_TICKS
        if tick < phrase.total_ticks:
            conductor.append(
                (
                    tick,
                    6,
                    mido.MetaMessage("marker", text=f"CUT_BAR_{bar + 1:02d}", time=0),
                )
            )
    conductor.append(
        (phrase.total_ticks, 7, mido.MetaMessage("marker", text="CUT_END", time=0))
    )

    music = [(0, 0, mido.MetaMessage("track_name", name="Pinyin lyrics", time=0))]
    tick = 0
    for lyric, pitch, duration, rest in zip(
        phrase.note_lyrics, phrase.pitches, phrase.durations, phrase.rests, strict=True
    ):
        music.append((tick, 1, mido.MetaMessage("lyrics", text=lyric, time=0)))
        music.append(
            (
                tick,
                2,
                mido.Message("note_on", channel=0, note=pitch, velocity=86, time=0),
            )
        )
        end = tick + duration
        music.append(
            (
                end,
                0,
                mido.Message("note_off", channel=0, note=pitch, velocity=0, time=0),
            )
        )
        tick = end + rest
    if tick != phrase.total_ticks:
        raise ValueError("Phrase timeline does not end at its marked cut point.")
    mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)
    for events in (conductor, music):
        track = mido.MidiTrack()
        previous = 0
        for absolute, _, message in sorted(events, key=lambda item: (item[0], item[1])):
            message.time = absolute - previous
            track.append(message)
            previous = absolute
        track.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(track)
    return mid


def encode_variable_length(value: int) -> bytes:
    if not 0 <= value <= 0x0FFFFFFF:
        raise ValueError(f"MIDI delta time is outside the supported range: {value}")
    encoded = [value & 0x7F]
    value >>= 7
    while value:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(encoded))


def append_track_events(spool, events, previous_tick):
    encoded = bytearray()
    for absolute_tick, _, message in sorted(events, key=lambda item: (item[0], item[1])):
        if absolute_tick < previous_tick:
            raise ValueError("MIDI events must be appended in chronological order.")
        encoded.extend(encode_variable_length(absolute_tick - previous_tick))
        encoded.extend(message.bytes())
        previous_tick = absolute_tick
    spool.write(encoded)
    return previous_tick


def create_midi_spool(name, output_dir, stack):
    conductor = stack.enter_context(
        tempfile.TemporaryFile(mode="w+b", dir=output_dir)
    )
    music = stack.enter_context(tempfile.TemporaryFile(mode="w+b", dir=output_dir))
    state = {
        "name": name,
        "conductor": conductor,
        "music": music,
        "conductor_tick": 0,
        "music_tick": 0,
        "timeline_ticks": 0,
        "segment_count": 0,
    }
    state["conductor_tick"] = append_track_events(
        conductor,
        [
            (0, 0, mido.MetaMessage("track_name", name="Conductor")),
            (0, 1, mido.MetaMessage("set_tempo", tempo=TEMPO)),
            (
                0,
                2,
                mido.MetaMessage("time_signature", numerator=4, denominator=4),
            ),
            (0, 3, mido.MetaMessage("key_signature", key="C")),
        ],
        0,
    )
    state["music_tick"] = append_track_events(
        music,
        [(0, 0, mido.MetaMessage("track_name", name="Pinyin lyrics"))],
        0,
    )
    return state


def append_phrase_to_midi(state, phrase: Phrase, pair_number: int):
    offset = state["timeline_ticks"]
    if state["segment_count"]:
        offset += SEGMENT_GAP_TICKS
    end_tick = offset + phrase.total_ticks
    pair_id = f"pair_{pair_number:06d}"

    conductor_events = [
        (offset, 0, mido.MetaMessage("marker", text=f"PAIR_{pair_id}")),
        (offset, 1, mido.MetaMessage("marker", text=f"CUT_START_{pair_id}")),
        (
            end_tick,
            7,
            mido.MetaMessage("marker", text=f"CUT_END_{pair_id}"),
        ),
    ]
    for bar in range(1, math.ceil(phrase.total_ticks / BAR_TICKS)):
        bar_tick = bar * BAR_TICKS
        if bar_tick < phrase.total_ticks:
            conductor_events.append(
                (
                    offset + bar_tick,
                    6,
                    mido.MetaMessage(
                        "marker", text=f"CUT_BAR_{pair_id}_{bar + 1:02d}"
                    ),
                )
            )
    state["conductor_tick"] = append_track_events(
        state["conductor"], conductor_events, state["conductor_tick"]
    )

    music_events = []
    tick = offset
    for lyric, pitch, duration, rest in zip(
        phrase.note_lyrics, phrase.pitches, phrase.durations, phrase.rests, strict=True
    ):
        music_events.append((tick, 1, mido.MetaMessage("lyrics", text=lyric)))
        music_events.append(
            (
                tick,
                2,
                mido.Message("note_on", channel=0, note=pitch, velocity=86),
            )
        )
        note_end = tick + duration
        music_events.append(
            (
                note_end,
                0,
                mido.Message("note_off", channel=0, note=pitch, velocity=0),
            )
        )
        tick = note_end + rest
    if tick != end_tick:
        raise ValueError("Phrase timeline does not end at its marked cut point.")
    state["music_tick"] = append_track_events(
        state["music"], music_events, state["music_tick"]
    )
    state["timeline_ticks"] = end_tick
    state["segment_count"] += 1
    return offset, end_tick


def save_spooled_midi(state, output_path):
    end_message = mido.MetaMessage("end_of_track")
    state["conductor_tick"] = append_track_events(
        state["conductor"],
        [(state["timeline_ticks"], 0, end_message)],
        state["conductor_tick"],
    )
    state["music_tick"] = append_track_events(
        state["music"],
        [(state["timeline_ticks"], 0, end_message)],
        state["music_tick"],
    )

    with Path(output_path).open("wb") as midi_file:
        midi_file.write(
            b"MThd" + struct.pack(">IHHH", 6, 1, 2, TICKS_PER_BEAT)
        )
        for spool in (state["conductor"], state["music"]):
            track_length = spool.tell()
            spool.seek(0)
            midi_file.write(b"MTrk" + struct.pack(">I", track_length))
            shutil.copyfileobj(spool, midi_file)


def generate(args):
    source_text = read_text(args.corpus)
    runs = pinyin_runs(source_text)
    simplified_length = len(OpenCC("t2s").convert(source_text))
    rng = np.random.default_rng(args.seed)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")

    names = ["base"] + [
        f"variant_{index:02d}" for index in range(1, args.variants_per_base + 1)
    ]
    base_count = 0
    turn_note_events = 0
    note_events = 0
    duration_min = float("inf")
    duration_max = 0.0
    seconds_per_tick = TEMPO / 1_000_000 / TICKS_PER_BEAT
    progress = tqdm(
        total=args.bases if args.bases is not None else args.hours,
        unit="phrase" if args.bases is not None else "h",
        desc="Generating long MIDI",
    )
    with ExitStack() as stack:
        writers = {
            name: create_midi_spool(name, out, stack) for name in names
        }
        lab_files = {
            name: stack.enter_context((out / f"{name}.lab").open("w", encoding="utf8"))
            for name in names
        }
        manifest = stack.enter_context((out / "pairs.jsonl").open("w", encoding="utf8"))
        while (
            args.bases is not None and base_count < args.bases
        ) or (
            args.hours is not None
            and writers["base"]["timeline_ticks"] * seconds_per_tick
            < args.hours * 3600
        ):
            previous_base_ticks = writers["base"]["timeline_ticks"]
            pair_number = base_count + 1
            pair_id = f"pair_{pair_number:06d}"
            base = make_phrase(
                runs,
                args.min_seconds,
                args.max_seconds,
                rng,
                turn_ratio=args.turn_ratio,
                turn_symbol=args.turn_symbol,
            )
            phrases = [base] + [
                make_variant(base, rng, args.min_seconds, args.max_seconds)
                for _ in range(args.variants_per_base)
            ]
            segment_rows = {}
            for name, phrase in zip(names, phrases, strict=True):
                start_tick, end_tick = append_phrase_to_midi(
                    writers[name], phrase, pair_number
                )
                start_seconds = round(start_tick * seconds_per_tick, 6)
                end_seconds = round(end_tick * seconds_per_tick, 6)
                duration_seconds = (end_tick - start_tick) * seconds_per_tick
                lab_files[name].write(
                    f"{start_seconds:.6f} {end_seconds:.6f} {pair_id}\n"
                )
                segment_rows[name] = {
                    "midi": f"{name}.mid",
                    "lab": f"{name}.lab",
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                    "duration_seconds": duration_seconds,
                    "turn_note_count": phrase.turn_count,
                    "turn_note_ratio": phrase.turn_count / len(phrase.note_lyrics),
                }
                turn_note_events += phrase.turn_count
                note_events += len(phrase.note_lyrics)
                duration_min = min(duration_min, duration_seconds)
                duration_max = max(duration_max, duration_seconds)
            manifest.write(
                json.dumps(
                    {
                        "pair_id": pair_id,
                        "pinyin": list(base.syllables),
                        "note_lyrics": list(base.note_lyrics),
                        "turn_symbol": args.turn_symbol,
                        "source_character_range_in_simplified_text": list(
                            base.source_char_range
                        ),
                        "segments": segment_rows,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            base_count += 1
            if args.bases is not None:
                progress.update(1)
            else:
                elapsed_ticks = (
                    writers["base"]["timeline_ticks"] - previous_base_ticks
                )
                progress.update(elapsed_ticks * seconds_per_tick / 3600)
            progress.set_postfix(segments=base_count)

        for name, writer in writers.items():
            save_spooled_midi(writer, out / f"{name}.mid")
    progress.close()

    midi_duration_hours = {
        name: writer["timeline_ticks"] * seconds_per_tick / 3600
        for name, writer in writers.items()
    }
    (out / "dataset.json").write_text(
        json.dumps(
            {
                "corpus": str(args.corpus.resolve()),
                "corpus_bytes": args.corpus.stat().st_size,
                "seed": args.seed,
                "tempo_bpm": 120,
                "time_signature": "4/4",
                "phrase_segments": base_count,
                "variants_per_base": args.variants_per_base,
                "target_base_hours": args.hours,
                "base_midi_hours": midi_duration_hours["base"],
                "midi_duration_hours": midi_duration_hours,
                "total_midi_hours": sum(midi_duration_hours.values()),
                "midi_files": len(names),
                "lab_files": len(names),
                "segment_gap_seconds": SEGMENT_GAP_TICKS * seconds_per_tick,
                "phrase_duration_seconds": {"min": duration_min, "max": duration_max},
                "per_note_pitch_offset_semitones": list(
                    VARIANT_PITCH_OFFSET_SEMITONES
                ),
                "per_note_pitch_range_midi": list(VARIANT_PITCH_RANGE_MIDI),
                "per_note_duration_stretch_ratio": list(
                    VARIANT_NOTE_STRETCH_RANGE
                ),
                "turn_ratio_target": args.turn_ratio,
                "turn_symbol": args.turn_symbol,
                "turn_note_events": turn_note_events,
                "note_events": note_events,
                "turn_note_ratio_actual": turn_note_events / note_events,
                "output": str(out),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )
    durations_text = ", ".join(
        f"{name}={hours:.2f}h" for name, hours in midi_duration_hours.items()
    )
    print(
        f"Generated {base_count} cuttable phrases into {len(names)} long MIDI files "
        f"with matching .lab files. Duration {durations_text}. "
        f"Turn notes {turn_note_events}/{note_events} "
        f"({turn_note_events / note_events:.1%}). Output: {out}",
        flush=True,
    )
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    amount = parser.add_mutually_exclusive_group()
    amount.add_argument(
        "--bases",
        type=int,
        help="exact number of phrase segments; default is 100",
    )
    amount.add_argument(
        "--hours",
        type=float,
        help="target duration of the long base MIDI; variants have similar durations",
    )
    parser.add_argument(
        "--variants-per-base",
        type=int,
        default=2,
        help="number of matching long variant MIDI files",
    )
    parser.add_argument("--min-seconds", type=float, default=5.0)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--turn-ratio",
        type=float,
        default=0.15,
        help="target fraction of MIDI note events that are turn continuation notes (default: 0.15)",
    )
    parser.add_argument(
        "--turn-symbol",
        choices=("-", "+"),
        default="-",
        help="lyrics marker used for turn continuation notes (default: -)",
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.bases is None and args.hours is None:
        args.bases = 100
    if args.bases is not None and args.bases < 1:
        raise ValueError("--bases must be positive")
    if args.hours is not None and args.hours <= 0:
        raise ValueError("--hours must be positive")
    if args.variants_per_base < 1:
        raise ValueError("--variants-per-base must be at least one")
    if not 0 <= args.turn_ratio <= 0.5:
        raise ValueError("--turn-ratio must be between 0 and 0.5")
    if (
        args.min_seconds < 5
        or args.max_seconds > 20
        or args.min_seconds >= args.max_seconds
    ):
        raise ValueError(
            "Phrase bounds must satisfy 5 <= min-seconds < max-seconds <= 20"
        )
    if not args.corpus.is_file():
        raise FileNotFoundError(args.corpus)
    generate(args)


if __name__ == "__main__":
    main()
