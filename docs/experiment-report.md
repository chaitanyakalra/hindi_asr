# Hindi ASR: Experiment Report

## Objective

Explore Hindi automatic speech recognition by fine-tuning Whisper Small, comparing its output with a pretrained baseline, and examining transcription errors. The repository also contains experiments in transcript cleanup, spelling classification, and alternative evaluation.

## Speech recognition workflow

The preprocessing pipeline downloads recordings and timestamped transcripts, splits recordings into utterances, resamples audio to 16 kHz mono, normalizes text, and separates speakers into training and validation sets. The training script uses `openai/whisper-small`; the evaluation workflow targets the Hindi (`hi_in`) FLEURS test split.

The source experiment used a Hindi speech dataset associated with Josh Talks. Training audio, the source spreadsheet, and the model checkpoint are not included here. The scripts require accessible inputs and may need adaptation for a different dataset.

## Reported results

The original report and the saved [experiment summary](../results/experiment_summary.json) give the following figures:

| Model | Reported word error rate |
| --- | ---: |
| Pretrained Whisper Small | 85.37% |
| Fine-tuned Whisper Small | 39.13% |
| Relative WER reduction | 54.2% |

The original report describes evaluation on 418 FLEURS Hindi test utterances. These values should be treated as **reported results, not independently reproduced results**. The model checkpoint and full evaluation environment are unavailable in this repository. The original report describes punctuation normalization, whereas the standalone evaluation script passes predictions and references directly to the metric. Reproduction requires establishing the exact normalization and evaluation configuration.

A local review of the archived prediction files found 418 rows in each file, but the reference word totals differ between baseline and fine-tuned files. A simple whitespace-token calculation also did not reproduce the reported WERs. Verify that both systems use the same references and normalization before drawing a definitive comparison.

## Error analysis

The saved summary records four automatic error labels: `SCHWA_OTHER` (309), `HOMOPHONE` (61), `HONORIFIC_DROP` (32), and `LOANWORD` (16). The analysis script assigns labels using ordered heuristics and falls back to `SCHWA_OTHER`. These are broad, mutually exclusive rule-based labels; they are not a manually validated causal breakdown. The original report proposes improvements such as text normalization, language-model rescoring, and additional training data. Their effectiveness remains to be tested.

## Related experiments

- **Transcript cleanup:** experiments with post-processing ASR output.
- **Spelling classification:** dictionary and rule-based labeling of Hindi vocabulary with confidence levels. The original submission reports 21 correct labels out of 40 manually reviewed low-confidence examples; this small subset is not an estimate of overall classifier accuracy.
- **Lattice-based evaluation:** compares standard WER with a variant using alternatives drawn from the model outputs. Since the system being evaluated contributes to its own lattice, an accepted alternative is not necessarily correct. The metric is exploratory and cannot establish that a transcript is valid without independent references or human review.

## Reproducibility notes

The archived local manifests contain 5,941 total segments (5,384 training and 557 validation), while the original report describes approximately 18,330 segments. The source of this discrepancy has not been established. Training inputs and checkpoint, exact data version, preprocessing, evaluation normalization, and shared test references should be recorded before repeating or extending the experiment.

This report is a project-oriented synthesis of the original experiment report and submission, with claims qualified against the saved artifacts and current code.
