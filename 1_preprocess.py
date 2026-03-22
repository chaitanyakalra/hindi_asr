"""
Step 1: Data Preprocessing
Reads FT_Data.xlsx, downloads audio + transcription JSON from GCP,
segments long recordings into utterance-level clips, normalises text,
and saves a HuggingFace-compatible dataset to disk.

Usage:
    python 1_preprocess.py \
        --xlsx "C:/Users/chiat/Downloads/FT Data.xlsx" \
        --out_dir "./data/processed"
"""

import argparse
import json
import os
import re
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import requests
import soundfile as sf
from tqdm import tqdm

# ── constants ────────────────────────────────────────────────────
SAMPLE_RATE = 16_000
MIN_DURATION = 0.5   # seconds
MAX_DURATION = 29.5  # Whisper hard limit is 30 s
BOUNDARY_BUF = 0.2   # 200 ms padding around each segment


def fetch_json(url: str) -> dict:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_audio(url: str, tmp_path: Path) -> np.ndarray:
    """Download wav and resample to 16 kHz mono."""
    resp = requests.get(url, timeout=120, stream=True)
    resp.raise_for_status()
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    audio, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, mono=True)
    return audio


def normalise_text(text: str) -> str:
    """NFC normalise, strip noise markers, collapse whitespace."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"<[^>]+>|\[[^\]]+\]", "", text)   # remove <uh>, [noise] etc.
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_segments(audio: np.ndarray, transcript_json):
    """
    Parse transcription JSON for word-level or segment-level timestamps and yield
    (audio_array, text) pairs for each utterance segment.
    """
    segments = []

    # ── schema variant A: list of segments ───────────────────
    if isinstance(transcript_json, list):
        for s in transcript_json:
            start = float(s.get("start", 0))
            end   = float(s.get("end", 0))
            text  = s.get("text", s.get("transcript", ""))
            if text:
                segments.append((start, end, text))

    # ── schema variant B: dictionary with word/results ────────
    elif isinstance(transcript_json, dict):
        words = transcript_json.get("words") or transcript_json.get("results", [])
        if words:
            # group consecutive words into ~sentence chunks using a
            # 0.5 s silence gap heuristic
            chunk_words, chunk_start, prev_end = [], None, 0.0
            for w in words:
                start = float(w.get("start", w.get("startTime", 0)))
                end   = float(w.get("end",   w.get("endTime",   0)))
                word  = w.get("word", w.get("alternatives", [{}])[0].get("transcript", ""))
                if chunk_start is None:
                    chunk_start = start
                if start - prev_end > 0.5 and chunk_words:
                    segments.append((chunk_start, prev_end, " ".join(chunk_words)))
                    chunk_words, chunk_start = [], start
                chunk_words.append(word)
                prev_end = end
            if chunk_words:
                segments.append((chunk_start, prev_end, " ".join(chunk_words)))

        # ── schema variant C: flat text, no timestamps ───────────────
        else:
            text = transcript_json.get("text", "")
            if text:
                total_dur = len(audio) / SAMPLE_RATE
                segments.append((0.0, total_dur, text))

    results = []
    for seg_start, seg_end, text in segments:
        text = normalise_text(text)
        if not text:
            continue
        s = max(0, int((seg_start - BOUNDARY_BUF) * SAMPLE_RATE))
        e = min(len(audio), int((seg_end + BOUNDARY_BUF) * SAMPLE_RATE))
        clip = audio[s:e]
        dur = len(clip) / SAMPLE_RATE
        if MIN_DURATION <= dur <= MAX_DURATION:
            results.append({"audio": clip, "text": text, "duration": dur})
    return results


def main(xlsx_path: str, out_dir: str):
    out = Path(out_dir)
    audio_dir = out / "clips"
    audio_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(xlsx_path)
    print(f"Loaded {len(df)} recordings from {xlsx_path}")

    all_samples = []
    tmp_wav = Path("./tmp_download.wav")

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing recordings"):
        rec_id    = row["recording_id"]
        # The data was moved from 'joshtalks-data-collection/hq_data/hi/' to 'upload_goai/'
        raw_audio_url = row["rec_url_gcp"]
        raw_trans_url = row["transcription_url_gcp"]

        old_base = "joshtalks-data-collection/hq_data/hi/"
        new_base = "upload_goai/"

        audio_url = raw_audio_url.replace(old_base, new_base)
        trans_url = raw_trans_url.replace(old_base, new_base)

        try:
            trans_json = fetch_json(trans_url)
            audio      = fetch_audio(audio_url, tmp_wav)
        except Exception as e:
            print(f"  [SKIP] {rec_id}: {e}")
            continue

        segs = extract_segments(audio, trans_json)
        for i, seg in enumerate(segs):
            fname = f"{rec_id}_{i:04d}.wav"
            fpath = audio_dir / fname
            sf.write(fpath, seg["audio"], SAMPLE_RATE)
            all_samples.append({
                "audio_path": str(fpath),
                "text":       seg["text"],
                "duration":   round(seg["duration"], 3),
                "recording_id": rec_id,
                "speaker_id": row["user_id"],
            })

    if tmp_wav.exists():
        tmp_wav.unlink()

    # ── save manifest ────────────────────────────────────────────
    manifest_path = out / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\nDone. {len(all_samples)} segments saved to {out_dir}")
    print(f"Manifest: {manifest_path}")

    # ── speaker-stratified 90/10 split ───────────────────────────
    speakers = list({s["speaker_id"] for s in all_samples})
    np.random.seed(42)
    np.random.shuffle(speakers)
    val_speakers = set(speakers[:max(1, len(speakers) // 10)])
    train, val = [], []
    for s in all_samples:
        (val if s["speaker_id"] in val_speakers else train).append(s)

    for split, samples in [("train", train), ("val", val)]:
        path = out / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"{split}: {len(samples)} samples -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx",    required=True, help="Path to FT Data.xlsx")
    parser.add_argument("--out_dir", default="./data/processed")
    args = parser.parse_args()
    main(args.xlsx, args.out_dir)
