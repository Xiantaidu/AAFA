# Pinyin MIDI preparation

The optional generator creates matched long-base and variant MIDI files from a user-supplied Chinese text corpus. Install the pinyin extra before use:

    python -m pip install -e ".[pinyin]"

Generate by target duration:

    python -m preprocessing.generate_pinyin_midi --corpus path/to/corpus.txt --hours 50 --variants-per-base 4 --turn-symbol=- --turn-ratio 0.15 --output dataset/pinyin_midi_50h

Or generate a fixed number of bases:

    python -m preprocessing.generate_pinyin_midi --corpus path/to/corpus.txt --bases 100 --variants-per-base 4 --output dataset/pinyin_midi_100

The command records its random seed and a summary in the output directory. Keep generated MIDI and text-derived assets with local data, outside Git.
