import json
from dataclasses import replace

import mido
import numpy as np

from aafa.pinyin_midi import (
    TICKS_PER_SIXTEENTH,
    TEMPO,
    TICKS_PER_BEAT,
    add_turns,
    build_events,
    main,
    make_phrase,
    make_variant,
    VARIANT_NOTE_STRETCH_RANGE,
    VARIANT_PITCH_OFFSET_SEMITONES,
    VARIANT_PITCH_RANGE_MIDI,
    VARIANT_TICK_UNIT,
)


def test_turn_notes_keep_syllable_sequence_and_duration():
    syllables = tuple(f"py{index}" for index in range(20))
    pitches = tuple(60 for _ in syllables)
    durations = tuple(8 * TICKS_PER_SIXTEENTH for _ in syllables)
    rests = tuple(0 for _ in syllables)

    lyrics, turned_pitches, turned_durations, turned_rests, turn_count = add_turns(
        syllables,
        pitches,
        durations,
        rests,
        turn_ratio=0.15,
        turn_symbol="+",
        rng=np.random.default_rng(12),
    )

    assert turn_count == 4
    assert lyrics.count("+") == turn_count
    assert tuple(lyric for lyric in lyrics if lyric != "+") == syllables
    assert len(turned_pitches) == len(turned_durations) == len(turned_rests) == len(lyrics)
    assert sum(turned_durations) == sum(durations)
    assert sum(turned_rests) == sum(rests)
    assert all(
        duration >= TICKS_PER_SIXTEENTH for duration in turned_durations
    )


def test_pair_midi_round_trip_preserves_turns_and_cut_markers(tmp_path):
    syllables = tuple("ni hao shi jie".split()) * 10
    base = make_phrase(
        [(0, syllables)],
        min_seconds=5,
        max_seconds=20,
        rng=np.random.default_rng(8),
        turn_symbol="-",
    )
    variant = make_variant(
        base,
        rng=np.random.default_rng(19),
        min_seconds=5,
        max_seconds=20,
    )

    assert variant.note_lyrics == base.note_lyrics
    assert base.note_lyrics.count("-") == base.turn_count
    for index, phrase in enumerate((base, variant)):
        midi_path = tmp_path / f"phrase_{index}.mid"
        build_events(phrase, pair_number=1, label="base").save(midi_path)
        loaded = mido.MidiFile(midi_path)
        lyrics = [
            message.text
            for track in loaded.tracks
            for message in track
            if message.type == "lyrics"
        ]
        markers = [
            message.text
            for track in loaded.tracks
            for message in track
            if message.type == "marker"
        ]
        note_ons = [
            message
            for track in loaded.tracks
            for message in track
            if message.type == "note_on" and message.velocity > 0
        ]
        assert lyrics == list(phrase.note_lyrics)
        assert len(note_ons) == len(phrase.note_lyrics)
        assert "CUT_START" in markers
        assert "CUT_END" in markers
        assert sum(
            message.tempo
            for track in loaded.tracks
            for message in track
            if message.type == "set_tempo"
        ) == TEMPO
        duration_seconds = phrase.total_ticks * TEMPO / 1_000_000 / TICKS_PER_BEAT
        assert 5 <= duration_seconds <= 20


def test_pair_metadata_is_json_serializable():
    phrase = make_phrase(
        [(0, ("ma",) * 50)],
        min_seconds=5,
        max_seconds=20,
        rng=np.random.default_rng(5),
    )
    payload = {
        "pinyin": list(phrase.syllables),
        "note_lyrics": list(phrase.note_lyrics),
        "turn_note_ratio": phrase.turn_count / len(phrase.note_lyrics),
    }
    assert json.loads(json.dumps(payload))["note_lyrics"] == list(phrase.note_lyrics)


def test_variant_draws_pitch_and_stretch_independently_for_each_note():
    base = make_phrase(
        [(0, ("ni",) * 100)],
        min_seconds=5,
        max_seconds=20,
        rng=np.random.default_rng(8),
    )
    edge_pitches = tuple(
        48 if index % 2 == 0 else 72 for index in range(len(base.pitches))
    )
    base = replace(base, pitches=edge_pitches)
    seed = 19
    expected_rng = np.random.default_rng(seed)
    minimum_pitch, maximum_pitch = VARIANT_PITCH_OFFSET_SEMITONES
    offsets = expected_rng.integers(
        minimum_pitch, maximum_pitch + 1, size=len(base.pitches)
    )
    stretches = expected_rng.uniform(
        *VARIANT_NOTE_STRETCH_RANGE, size=len(base.durations)
    )
    expected_durations = tuple(
        max(1, round(ticks / VARIANT_TICK_UNIT * stretch)) * VARIANT_TICK_UNIT
        for ticks, stretch in zip(base.durations, stretches, strict=True)
    )

    variant = make_variant(
        base,
        rng=np.random.default_rng(seed),
        min_seconds=5,
        max_seconds=20,
    )

    pitch_deltas = tuple(
        variant_pitch - base_pitch
        for variant_pitch, base_pitch in zip(
            variant.pitches, base.pitches, strict=True
        )
    )
    expected_pitches = tuple(
        int(np.clip(pitch + offset, *VARIANT_PITCH_RANGE_MIDI))
        for pitch, offset in zip(base.pitches, offsets, strict=True)
    )
    assert variant.pitches == expected_pitches
    assert all(
        VARIANT_PITCH_RANGE_MIDI[0] <= pitch <= VARIANT_PITCH_RANGE_MIDI[1]
        for pitch in variant.pitches
    )
    assert min(pitch_deltas) >= minimum_pitch
    assert max(pitch_deltas) <= maximum_pitch
    assert len(set(pitch_deltas)) > 1
    assert variant.durations == expected_durations
    assert len(set(variant.durations)) > 1


def test_generator_writes_one_long_midi_and_lab_per_version(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("你好吗世界" * 100, encoding="utf-8")
    output = tmp_path / "bundle"

    main(
        [
            "--bases",
            "2",
            "--variants-per-base",
            "2",
            "--seed",
            "12",
            "--corpus",
            str(corpus),
            "--output",
            str(output),
        ]
    )

    names = ("base", "variant_01", "variant_02")
    assert sorted(path.name for path in output.glob("*.mid")) == [
        "base.mid",
        "variant_01.mid",
        "variant_02.mid",
    ]
    assert sorted(path.name for path in output.glob("*.lab")) == [
        "base.lab",
        "variant_01.lab",
        "variant_02.lab",
    ]
    manifest = [
        json.loads(line)
        for line in (output / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(manifest) == 2

    for name in names:
        midi = mido.MidiFile(output / f"{name}.mid")
        assert len(midi.tracks) == 2
        assert any(
            message.type == "set_tempo" and message.tempo == TEMPO
            for message in midi.tracks[0]
        )
        absolute_tick = 0
        marker_ticks = {}
        for message in midi.tracks[0]:
            absolute_tick += message.time
            if message.type == "marker":
                marker_ticks[message.text] = absolute_tick

        lab_lines = (output / f"{name}.lab").read_text(encoding="utf-8").splitlines()
        assert len(lab_lines) == 2
        for pair in manifest:
            segment = pair["segments"][name]
            line = next(row for row in lab_lines if row.endswith(pair["pair_id"]))
            start_seconds, end_seconds, label = line.split()
            assert label == pair["pair_id"]
            assert float(start_seconds) == segment["start_seconds"]
            assert float(end_seconds) == segment["end_seconds"]
            assert marker_ticks[f"CUT_START_{label}"] == round(
                float(start_seconds) / (TEMPO / 1_000_000 / TICKS_PER_BEAT)
            )
            assert marker_ticks[f"CUT_END_{label}"] == round(
                float(end_seconds) / (TEMPO / 1_000_000 / TICKS_PER_BEAT)
            )

    dataset = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    assert dataset["phrase_segments"] == 2
    assert dataset["midi_files"] == 3
    assert dataset["lab_files"] == 3
