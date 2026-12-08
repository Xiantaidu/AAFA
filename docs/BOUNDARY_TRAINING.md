# Phone-boundary training

The boundary head predicts phone onset and offset events from the model's frame features. It is trained from supplied timing intervals and is separate from vowel/consonant classification.

## Targets and unknown regions

The default target places an event distribution at each supported onset and offset. Unknown gaps, unsupported labels, and crop edges do not become phone boundaries. The default target sigma is 20 ms and the event-matching tolerance is 30 ms. The validation report records these settings with the checkpoint.

## Start a boundary-only run

Use a selected alignment checkpoint and a new run directory:

    python -m training.train_real_pairs --data dataset/pairs --init-checkpoint outputs/example/best.pt --run-dir outputs/boundary-run --boundary-only --boundary-head conv3 --boundary-learning-rate 1e-4 --phone-boundary-weight 0.10 --phone-type-language zh --epochs 2 --device cuda --save-every-steps 1000

Boundary-only mode freezes the alignment model and trains the boundary head on unique recording windows. Keep the package, target construction, language setting, and validation split fixed when resuming.

## Evaluate boundaries

    python -m scripts.evaluate_phone_boundaries --checkpoint outputs/boundary-run/best_boundary.pt --data dataset/pairs --output outputs/boundary-run/calibration.json --language zh --device cuda

The evaluator reports onset and offset event precision, recall, and F1 at the configured tolerance. Calibration on a validation split does not establish performance on an independent test set. Agreement with unreviewed machine labels is teacher agreement, not human accuracy.

## Inference guidance

When a selected checkpoint includes a trained boundary head, the affine decoder uses boundary guidance weight 0.25 by default. This is an initial operating setting, not a validated optimum. Record the weight with standalone validation metrics. Use weight 0 only for a clearly labeled comparison.
