# ── CELL 7 (FIXED): Load FLEURS + Evaluate both models ───────────
# google/fleurs no longer supports trust_remote_code or loading scripts.
# It is now available as a standard Parquet dataset on HuggingFace.
# Use "facebook/multilingual_librispeech" is NOT needed — just use the
# correct repo path below which has no loading script.

import os, csv, torch, numpy as np
from tqdm.auto import tqdm
import evaluate
from datasets import load_dataset
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# ── FLEURS fix: use parquet branch directly ───────────────────────
print('Loading FLEURS hi_in test set (Parquet version)...')

# Method 1: direct parquet files — most reliable, no script needed
try:
    fleurs = load_dataset(
        "parquet",
        data_files={"test": "hf://datasets/google/fleurs/hi_in/test-*.parquet"},
        split="test"
    )
    print(f"Loaded {len(fleurs)} test utterances via Parquet.")

except Exception as e1:
    print(f"Parquet method failed: {e1}")
    # Method 2: fleurs-r — community re-upload without loading script
    try:
        fleurs = load_dataset("sanchit-gandhi/fleurs", "hi_in", split="test")
        print(f"Loaded {len(fleurs)} test utterances via fleurs-r mirror.")
    except Exception as e2:
        print(f"Mirror also failed: {e2}")
        # Method 3: manual parquet download as last resort
        import requests, io
        from datasets import Dataset
        import pyarrow.parquet as pq

        url = "https://huggingface.co/datasets/google/fleurs/resolve/main/hi_in/test-00000-of-00001.parquet"
        headers = {"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"}
        r = requests.get(url, headers=headers)
        table = pq.read_table(io.BytesIO(r.content))
        fleurs = Dataset(table)
        print(f"Loaded {len(fleurs)} test utterances via direct download.")

# ── Detect the correct column names ──────────────────────────────
# Different versions of FLEURS use different column names
print("Dataset columns:", fleurs.column_names)

# transcription column: 'transcription' or 'raw_transcription'
TRANS_COL  = 'transcription' if 'transcription' in fleurs.column_names else 'raw_transcription'
# audio column: always 'audio'
AUDIO_COL  = 'audio'
print(f"Using: audio='{AUDIO_COL}', transcription='{TRANS_COL}'")

# ── eval function (updated to use detected column names) ──────────
def run_eval(mdl, proc, dataset, label):
    forced = proc.get_decoder_prompt_ids(language=LANGUAGE, task=TASK)
    metric = evaluate.load('wer')
    refs, preds, records = [], [], []
    batch_a, batch_r = [], []

    def flush():
        inp = proc(
            batch_a, sampling_rate=SR,
            return_tensors='pt', padding=True
        ).input_features.to(DEVICE)
        with torch.no_grad():
            ids = mdl.generate(inp, forced_decoder_ids=forced, max_new_tokens=448)
        hyps = proc.batch_decode(ids, skip_special_tokens=True)
        for r, h in zip(batch_r, hyps):
            refs.append(r); preds.append(h)
            records.append({'reference': r, 'prediction': h})
        batch_a.clear(); batch_r.clear()

    for item in tqdm(dataset, desc=label):
        audio_array = item[AUDIO_COL]
        # audio can be a dict {'array': ..., 'sampling_rate': ...} or raw array
        if isinstance(audio_array, dict):
            audio_array = audio_array['array']
        batch_a.append(np.array(audio_array, dtype=np.float32))
        batch_r.append(item[TRANS_COL])
        if len(batch_a) == 8:
            flush()
    if batch_a:
        flush()

    wer_val = metric.compute(predictions=preds, references=refs)
    return round(wer_val, 4), records

# ── 1. Baseline ───────────────────────────────────────────────────
print('\n[1/2] Evaluating baseline: openai/whisper-small')
b_proc  = WhisperProcessor.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)
b_model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(DEVICE)
base_wer, base_recs = run_eval(b_model, b_proc, fleurs, 'Baseline')
del b_model; torch.cuda.empty_cache()

# ── 2. Fine-tuned ─────────────────────────────────────────────────
print(f'\n[2/2] Evaluating fine-tuned model from {best_dir}')
ft_proc  = WhisperProcessor.from_pretrained(str(best_dir), language=LANGUAGE, task=TASK)
ft_model = WhisperForConditionalGeneration.from_pretrained(str(best_dir)).to(DEVICE)
ft_wer, ft_recs = run_eval(ft_model, ft_proc, fleurs, 'Fine-tuned')
del ft_model; torch.cuda.empty_cache()

# ── 3. Save predictions ───────────────────────────────────────────
for name, recs in [('baseline', base_recs), ('finetuned', ft_recs)]:
    p = RESULTS_DIR / f'{name}_predictions.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['reference', 'prediction'])
        w.writeheader(); w.writerows(recs)
    print(f'Saved: {p}')

# ── 4. Print results ──────────────────────────────────────────────
rel = (base_wer - ft_wer) / base_wer * 100
print('\n' + '='*55)
print(f'{"Model":<35} {"Hindi WER":>10}')
print('-'*55)
print(f'{"Whisper Small (Pretrained)":<35} {base_wer*100:>9.1f}%')
print(f'{"Fine-tuned Whisper Small":<35} {ft_wer*100:>9.1f}%')
print(f'\nRelative WER reduction: {rel:.1f}%')
print('='*55)
