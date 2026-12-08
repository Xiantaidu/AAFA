# Scripts

The scripts here support AAFA's data review, evaluation, and audit workflows. Run commands from the repository root. Point them at local manifests, recordings, annotations, and checkpoints.

- evaluate_phone_boundaries.py measures onset and offset agreement against supplied phone intervals.
- audit_phone_generalization.py reports vowel, consonant, and non-phonation behavior across selected evaluation groups.
- annotate_phone_review_batch.py prepares a local batch for human review.
- report_four_ideas_feasibility.py and summarize_alignment_search.py summarize saved experiment outputs.

Keep audio, reviewer notes, recording identifiers, generated listening pages, and report outputs in the local workspace. See the [documentation index](../docs/README.md) for supported training and inference commands.
