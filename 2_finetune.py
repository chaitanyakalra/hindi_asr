"""
Step 2: Fine-tune Whisper-small on the preprocessed Hindi dataset.
Reads train.jsonl / val.jsonl produced by 1_preprocess.py.

Usage:
    python 2_finetune.py \
        --data_dir "./data/processed" \
        --out_dir  "./models/whisper-small-hi"
"""

import argparse
import json
import os

# Fix for protobuf descriptor error in TensorFlow/Transformers
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import evaluate
import numpy as np
import torch
from torch.utils.data import Dataset
import soundfile as sf
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)

MODEL_ID      = "openai/whisper-small"
LANGUAGE      = "hindi"
TASK          = "transcribe"
SAMPLE_RATE   = 16_000
MAX_LABEL_LEN = 448   # Whisper decoder max


# ── Dataset ──────────────────────────────────────────────────────
class HindiASRDataset(Dataset):
    def __init__(self, jsonl_path: str, processor: WhisperProcessor):
        self.processor = processor
        self.samples = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        audio, _ = sf.read(s["audio_path"], dtype="float32")
        inputs = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        )
        input_features = inputs.input_features[0]
        labels = self.processor.tokenizer(
            s["text"],
            max_length=MAX_LABEL_LEN,
            truncation=True,
        ).input_ids
        return {"input_features": input_features, "labels": labels}


# ── Data collator ─────────────────────────────────────────────────
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # pad input features
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # pad labels; replace padding token id with -100 so loss ignores them
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        # remove bos token if present
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


# ── WER metric ────────────────────────────────────────────────────
def build_compute_metrics(processor):
    metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids   = pred.predictions
        label_ids  = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str  = processor.tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer = metric.compute(predictions=pred_str, references=label_str)
        return {"wer": round(wer, 4)}

    return compute_metrics


def main(data_dir: str, out_dir: str):
    data_dir = Path(data_dir)
    out_dir  = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANGUAGE, task=TASK)
    model     = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)

    # force Hindi language + transcribe task tokens during training
    model.generation_config.language = LANGUAGE
    model.generation_config.task     = TASK
    model.generation_config.forced_decoder_ids = None   # set per-batch via processor

    train_ds = HindiASRDataset(data_dir / "train.jsonl", processor)
    val_ds   = HindiASRDataset(data_dir / "val.jsonl",   processor)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=16,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,       # effective batch = 32
        learning_rate=1e-5,
        warmup_steps=500,
        num_train_epochs=5,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=MAX_LABEL_LEN,
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=2,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=processor.feature_extractor,
        data_collator=collator,
        compute_metrics=build_compute_metrics(processor),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()
    trainer.save_model(str(out_dir / "best"))
    processor.save_pretrained(str(out_dir / "best"))
    print(f"\nBest model saved to {out_dir / 'best'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data/processed")
    parser.add_argument("--out_dir",  default="./models/whisper-small-hi")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir)
