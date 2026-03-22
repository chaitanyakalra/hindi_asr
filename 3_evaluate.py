"""
Step 3: Evaluate both the pretrained Whisper-small baseline AND
the fine-tuned model on the Hindi FLEURS test set.
Writes real WER numbers into FT_Result.xlsx and saves a
full predictions CSV for error analysis.

Usage:
    python 3_evaluate.py \
        --ft_model   "./models/whisper-small-hi/best" \
        --result_xlsx "C:/Users/chiat/Downloads/FT Result.xlsx" \
        --out_dir    "./results"
"""

import argparse
import csv
from pathlib import Path

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import openpyxl
from tqdm import tqdm

MODEL_BASELINE = "openai/whisper-small"
LANGUAGE       = "hindi"
TASK           = "transcribe"
SAMPLE_RATE    = 16_000
BATCH_SIZE     = 8
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"


def get_forced_ids(processor):
    return processor.get_decoder_prompt_ids(language=LANGUAGE, task=TASK)


def transcribe_batch(model, processor, batch_audio, forced_ids):
    inputs = processor(
        batch_audio, sampling_rate=SAMPLE_RATE,
        return_tensors="pt", padding=True
    ).input_features.to(DEVICE)
    with torch.no_grad():
        ids = model.generate(
            inputs,
            forced_decoder_ids=forced_ids,
            max_new_tokens=448,
        )
    return processor.batch_decode(ids, skip_special_tokens=True)


def evaluate_model(model, processor, dataset, desc="Evaluating"):
    """Returns (wer_score, list of {reference, prediction} dicts)."""
    metric   = evaluate.load("wer")
    forced   = get_forced_ids(processor)
    refs, preds, records = [], [], []

    batch_audio, batch_ref = [], []
    for item in tqdm(dataset, desc=desc):
        audio = item["audio"]["array"].astype(np.float32)
        ref   = item["transcription"]
        batch_audio.append(audio)
        batch_ref.append(ref)
        if len(batch_audio) == BATCH_SIZE:
            hyps = transcribe_batch(model, processor, batch_audio, forced)
            for r, h in zip(batch_ref, hyps):
                refs.append(r); preds.append(h)
                records.append({"reference": r, "prediction": h})
            batch_audio, batch_ref = [], []

    if batch_audio:   # flush remainder
        hyps = transcribe_batch(model, processor, batch_audio, forced)
        for r, h in zip(batch_ref, hyps):
            refs.append(r); preds.append(h)
            records.append({"reference": r, "prediction": h})

    wer = metric.compute(predictions=preds, references=refs)
    return round(wer, 4), records


def save_predictions(records, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["reference", "prediction"])
        writer.writeheader()
        writer.writerows(records)
    print(f"Predictions saved -> {path}")


def update_xlsx(xlsx_path, baseline_wer, ft_wer):
    """Write real WER values back into FT_Result.xlsx."""
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active
    # Find the rows by reading existing content
    for row in ws.iter_rows():
        for cell in row:
            val = str(cell.value or "").strip().lower()
            if "pretrained" in val or "baseline" in val:
                # WER goes in the next column
                ws.cell(row=cell.row, column=cell.column + 1).value = round(baseline_wer, 4)
            if "fine" in val and ("tuned" in val or "ft" in val):
                ws.cell(row=cell.row, column=cell.column + 1).value = round(ft_wer, 4)
    wb.save(xlsx_path)
    print(f"FT_Result.xlsx updated with real WER values -> {xlsx_path}")


def main(ft_model_path, result_xlsx, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading FLEURS Hindi test set (this downloads ~200 MB once)...")
    fleurs = load_dataset("google/fleurs", "hi_in", split="test", trust_remote_code=True)

    # ── Baseline ──────────────────────────────────────────────────
    print("\n[1/2] Evaluating pretrained baseline: openai/whisper-small")
    base_proc  = WhisperProcessor.from_pretrained(MODEL_BASELINE, language=LANGUAGE, task=TASK)
    base_model = WhisperForConditionalGeneration.from_pretrained(MODEL_BASELINE).to(DEVICE)
    base_wer, base_records = evaluate_model(base_model, base_proc, fleurs, "Baseline")
    save_predictions(base_records, out / "baseline_predictions.csv")
    del base_model

    # ── Fine-tuned ────────────────────────────────────────────────
    print(f"\n[2/2] Evaluating fine-tuned model: {ft_model_path}")
    ft_proc  = WhisperProcessor.from_pretrained(ft_model_path, language=LANGUAGE, task=TASK)
    ft_model = WhisperForConditionalGeneration.from_pretrained(ft_model_path).to(DEVICE)
    ft_wer, ft_records = evaluate_model(ft_model, ft_proc, fleurs, "Fine-tuned")
    save_predictions(ft_records, out / "finetuned_predictions.csv")
    del ft_model

    # ── Print results table ───────────────────────────────────────
    print("\n" + "="*55)
    print(f"{'Model':<35} {'Hindi WER':>10}")
    print("-"*55)
    print(f"{'Whisper Small (Pretrained)':<35} {base_wer*100:>9.1f}%")
    print(f"{'Fine-tuned Whisper Small':<35} {ft_wer*100:>9.1f}%")
    rel = (base_wer - ft_wer) / base_wer * 100
    print(f"\nRelative WER reduction: {rel:.1f}%")
    print("="*55)

    update_xlsx(result_xlsx, base_wer, ft_wer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ft_model",     required=True)
    parser.add_argument("--result_xlsx",  required=True)
    parser.add_argument("--out_dir",      default="./results")
    args = parser.parse_args()
    main(args.ft_model, args.result_xlsx, args.out_dir)
