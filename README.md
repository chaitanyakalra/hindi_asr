# Hindi Speech Recognition and Evaluation

A collection of experiments for Hindi automatic speech recognition (ASR), from fine-tuning Whisper to analyzing transcripts and comparing evaluation methods. The project combines model training with text cleanup, spelling classification, and word error analysis. Read the [experiment report](docs/experiment-report.md) for methodology, results, and limitations.

## What is included

- **Speech recognition:** prepare segmented Hindi audio and fine-tune `openai/whisper-small`.
- **Evaluation and error analysis:** compare baseline and fine-tuned predictions on the Hindi FLEURS test set, then sample and categorize errors.
- **Transcript cleanup:** explore post-processing of ASR predictions in `transcript_cleanup.ipynb`.
- **Spelling classification:** apply dictionary and rule-based checks to Hindi words, with confidence labels for review.
- **Alternative WER evaluation:** compare standard word error rate (WER) with a lattice-based variant that accepts observed alternatives.

## Reported experiment

The checked-in [`results/experiment_summary.json`](results/experiment_summary.json) reports a baseline WER of **85.37%** and a fine-tuned WER of **39.13%** (a **54.2% relative reduction**). These figures are reported results and have not been independently reproduced. A review found discrepancies in the archived evaluation artifacts; see the [experiment report](docs/experiment-report.md) for details and limitations.

The lattice-based score is exploratory: the lattice is built from model outputs, including the outputs being evaluated. An accepted alternative is therefore not necessarily a correct transcription, and the resulting score should not be treated as standard WER or an independent assessment.

## Repository guide

| Files | Purpose |
| --- | --- |
| `1_preprocess.py` through `4_error_analysis.py` | Data preparation, training, evaluation, and error analysis |
| `speech_recognition.ipynb` | Fine-tuning and evaluation experiment |
| `transcript_cleanup.ipynb` | Transcript cleanup experiment |
| `spelling_classifier.py`, `spelling_classification.ipynb` | Hindi spelling classification |
| `lattice_wer.py`, `lattice_evaluation.ipynb` | Lattice-based evaluation experiment |
| `results/experiment_summary.json` | Saved summary of the fine-tuning experiment |
| `docs/experiment-report.md` | Methods, reported results, and reproducibility limitations |
| `Unique Words Data.xlsx`, `evaluation_data.xlsx` | Inputs for the spelling and lattice experiments |

## Setup

From the repository directory, install the Python dependencies:

```bash
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
```

Training is computationally intensive; a CUDA GPU is recommended. Downloading models, datasets, and source audio requires network access. The notebooks contain Kaggle-specific paths and may need changes for another environment.

## Fine-tuning pipeline

The preprocessing script expects an Excel file with `recording_id`, `user_id`, `rec_url_gcp`, and `transcription_url_gcp` columns. Audio and timestamped transcripts must be accessible at the supplied URLs. URLs must point directly to the audio and transcript files.

```bash
python 1_preprocess.py --xlsx "path/to/training-data.xlsx" --out_dir ./data/processed
python 2_finetune.py --data_dir ./data/processed --out_dir ./models/whisper-small-hi
python 3_evaluate.py --ft_model ./models/whisper-small-hi/best --result_xlsx "path/to/results.xlsx" --out_dir ./results
python 4_error_analysis.py --predictions ./results/finetuned_predictions.csv --out_dir ./results
```

The evaluation script modifies the supplied results workbook: it looks for cells containing baseline or fine-tuned labels and writes WER values in adjacent cells. Supply a suitable existing workbook and keep a copy if needed.

The source training spreadsheet, audio clips, and trained checkpoint are not included in this repository. Generate the JSONL manifests with accessible data before training. Dataset access and permission to use or redistribute its contents must be verified separately.

## Other experiments

Run the spelling classifier from the repository directory with `python spelling_classifier.py`; it reads `Unique Words Data.xlsx` and writes results to `results/`. Run `python lattice_wer.py` to evaluate the included `evaluation_data.xlsx` workbook. The corresponding notebooks provide additional context. These scripts use fixed input paths, so update the code if your files are elsewhere.
