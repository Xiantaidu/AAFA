# Phone-type generalization

Vowel and consonant predictions must work across languages, singers, and singing styles. A high two-class score on one language does not establish that generalization.

## Evaluation requirements

1. Hold out complete songs, recordings, and identifiable singers where the data allows. Check that transformed or cropped versions of a source recording do not cross splits.
2. Measure held-out languages separately. A model trained on one language needs a zero-shot evaluation on other languages; selecting settings against that evaluation turns it into development data.
3. Define labels consistently before comparing languages. Some writing systems group a vowel and its trailing nasal differently, and language-specific phoneme inventories may not map to the same binary boundary.
4. Include normal singing, breathy voice, weak onsets, clear consonants, nasals, breaths, silence, reverberation, denoising artifacts, and unclear pronunciation.
5. Keep direct acoustic predictions separate from inferred or context-estimated spans. Inference estimates are not new training annotations.

## Report

For each language, song, singer, and recording condition, report vowel and consonant precision, recall, F1, and macro averages. Also report silence and breath duration mislabeled as either class, phone-type transition error, confidence calibration, unknown coverage, and the error rate among accepted predictions.

Do not use a higher softmax threshold or a larger unknown fraction as proof that a known bad label was corrected. Review a representative sample independently and report human agreement separately from agreement with machine-generated labels.

## Candidate experiments

Compare the current frozen-feature classifier with (a) an explicit non-phonation class for confidently labeled silence and breath, (b) an acoustic branch that adds short-time spectral detail and context, and (c) multilingual training with singer, register, and recording-condition variation. Keep the split policy and metrics fixed across runs. Treat each change as a hypothesis until held-out results support it.

Boundary prediction, vowel/consonant classification, non-phonation detection, and downstream song alignment measure different behaviors; report them separately.
