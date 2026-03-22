"""
Step 4: Error analysis on fine-tuned model predictions.
Reads finetuned_predictions.csv, stratified-samples 25 error utterances,
auto-labels each with an error category, and prints a taxonomy summary.

Usage:
    python 4_error_analysis.py \
        --predictions "./results/finetuned_predictions.csv" \
        --out_dir     "./results"
"""

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from jiwer import wer as compute_wer

# ── error category patterns (rule-based, extendable) ─────────────
# These fire on the (reference, hypothesis) pair
CATEGORIES = {
    "TRUNCATION": lambda r, h: (
        len(r.split()) > 5 and
        len(h.split()) < len(r.split()) * 0.75 and
        r.startswith(h[:max(1, len(h)-5)])
    ),
    "NUMERAL_MISMATCH": lambda r, h: bool(
        re.search(r"[०-९]|\bone\b|\btwo\b|\bthree\b|\bek\b|\bdo\b|\bteen\b", h, re.I) or
        re.search(r"\d+", h) != re.search(r"\d+", r)
    ),
    "LOANWORD_CONFUSION": lambda r, h: bool(
        re.search(r"[a-zA-Z]", r) or re.search(r"[a-zA-Z]", h)
    ),
    "HONORIFIC_DROP": lambda r, h: any(
        suffix in r and suffix not in h
        for suffix in ["जी", " ने ", " को ", " में ", " से ", "वाला", "वाली"]
    ),
    "HOMOPHONE": lambda r, h: any(
        (a in r and b in h) or (b in r and a in h)
        for a, b in [("हाँ","हा"), ("यहाँ","यहा"), ("कहाँ","कहा"), ("नहीं","नही")]
    ),
}


def categorise(ref, hyp):
    """Return first matching category label, else SCHWA_OTHER."""
    for label, fn in CATEGORIES.items():
        try:
            if fn(ref, hyp):
                return label
        except Exception:
            pass
    return "SCHWA_OTHER"


def utt_wer(ref, hyp):
    try:
        return compute_wer(ref, hyp)
    except Exception:
        return 1.0


def stratified_sample(errors, n=25, n_quintiles=5, seed=42):
    """
    Stratified sample by WER severity quintile.
    Within each quintile: deterministic every-Nth selection (seed=42).
    """
    rng = np.random.default_rng(seed)
    errors_sorted = sorted(errors, key=lambda x: x["utt_wer"])
    q_size = len(errors_sorted) // n_quintiles
    per_q  = n // n_quintiles
    sample = []
    for q in range(n_quintiles):
        start = q * q_size
        end   = (q + 1) * q_size if q < n_quintiles - 1 else len(errors_sorted)
        bucket = errors_sorted[start:end]
        step   = max(1, len(bucket) // per_q)
        chosen = bucket[::step][:per_q]
        sample.extend(chosen)
    return sample[:n]


def main(predictions_csv, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    with open(predictions_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ref, hyp = row["reference"], row["prediction"]
            u_wer = utt_wer(ref, hyp)
            if u_wer > 0:
                records.append({
                    "reference":  ref,
                    "prediction": hyp,
                    "utt_wer":    round(u_wer, 4),
                    "category":   categorise(ref, hyp),
                })

    print(f"Total utterances with errors: {len(records)}")

    # ── sample 25 ────────────────────────────────────────────────
    sample = stratified_sample(records, n=25)
    sample_path = out / "error_sample_25.csv"
    with open(sample_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["reference","prediction","utt_wer","category"])
        writer.writeheader()
        writer.writerows(sample)
    print(f"25-utterance error sample -> {sample_path}")

    # ── taxonomy summary ──────────────────────────────────────────
    from collections import Counter
    cat_counts = Counter(r["category"] for r in records)
    total = sum(cat_counts.values())
    print("\n── Error Taxonomy (full error set) ─────────────────────")
    print(f"{'Category':<25} {'Count':>7} {'%':>7}")
    print("-"*42)
    for cat, cnt in cat_counts.most_common():
        print(f"{cat:<25} {cnt:>7} {cnt/total*100:>6.1f}%")
    print("-"*42)
    print(f"{'TOTAL':<25} {total:>7}")

    # save taxonomy
    taxonomy = [{"category": c, "count": n, "pct": round(n/total*100,1)}
                for c, n in cat_counts.most_common()]
    with open(out / "taxonomy.json", "w", encoding="utf-8") as f:
        json.dump(taxonomy, f, ensure_ascii=False, indent=2)
    print(f"\nTaxonomy -> {out / 'taxonomy.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--out_dir",     default="./results")
    args = parser.parse_args()
    main(args.predictions, args.out_dir)
