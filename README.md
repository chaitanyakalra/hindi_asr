# Hindi ASR Fine-tuning Pipeline

Fine-tune `openai/whisper-small` on the JoshTalks Hindi dataset and evaluate on FLEURS.

## Setup

```bash
cd C:\Users\chiat\Documents\GitHub\hindi_asr
pip install -r requirements.txt
```

## Run Order

### Step 1 — Preprocess
Downloads audio + transcription JSON from GCP, segments into utterance clips,
normalises text, saves train/val splits.

```bash
python 1_preprocess.py \
  --xlsx "C:/Users/chiat/Downloads/FT Data.xlsx" \
  --out_dir "./data/processed"
```
**Output:** `./data/processed/train.jsonl`, `val.jsonl`, and WAV clips in `./data/processed/clips/`

---

### Step 2 — Fine-tune
Fine-tunes Whisper-small on the processed data. Needs a GPU (CUDA).
On CPU it will run but take very long — use Google Colab or Kaggle if no local GPU.

```bash
python 2_finetune.py \
  --data_dir "./data/processed" \
  --out_dir  "./models/whisper-small-hi"
```
**Output:** Best checkpoint at `./models/whisper-small-hi/best/`

---

### Step 3 — Evaluate
Evaluates both the pretrained baseline and your fine-tuned model on FLEURS Hindi test.
Writes **real WER numbers** back into `FT Result.xlsx`.

```bash
python 3_evaluate.py \
  --ft_model    "./models/whisper-small-hi/best" \
  --result_xlsx "C:/Users/chiat/Downloads/FT Result.xlsx" \
  --out_dir     "./results"
```
**Output:** `baseline_predictions.csv`, `finetuned_predictions.csv`, updated `FT Result.xlsx`

---

### Step 4 — Error Analysis
Stratified-samples 25 error utterances, auto-labels categories, prints taxonomy.

```bash
python 4_error_analysis.py \
  --predictions "./results/finetuned_predictions.csv" \
  --out_dir     "./results"
```
**Output:** `error_sample_25.csv`, `taxonomy.json`

---

## File Structure
```
hindi_asr/
├── requirements.txt
├── 1_preprocess.py
├── 2_finetune.py
├── 3_evaluate.py
├── 4_error_analysis.py
├── data/
│   └── processed/
│       ├── train.jsonl
│       ├── val.jsonl
│       └── clips/          ← segmented WAV files
├── models/
│   └── whisper-small-hi/
│       └── best/           ← fine-tuned checkpoint
└── results/
    ├── baseline_predictions.csv
    ├── finetuned_predictions.csv
    ├── error_sample_25.csv
    └── taxonomy.json
```

## Notes
- Step 1 downloads ~20 GB of audio from GCP — run on a stable connection.
- Step 2 takes ~3–5 hours on a single A100; ~12 hours on a T4 (Colab free).
- If you don't have a GPU locally, upload the processed data to Google Colab and run `2_finetune.py` there, then download the `best/` checkpoint back here.
