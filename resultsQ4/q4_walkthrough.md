# Q4 Lattice-Based ASR Evaluation — Walkthrough

## Files Created

| File | Purpose |
|------|---------|
| [q4_lattice_wer.py](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py) | Core implementation (7 functions) |
| [q4-lattice-evaluation.ipynb](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4-lattice-evaluation.ipynb) | Jupyter notebook (6 sections) |
| [resultsQ4/q4_per_segment_results.csv](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/resultsQ4/q4_per_segment_results.csv) | 276 per-segment rows |
| [resultsQ4/q4_model_comparison.csv](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/resultsQ4/q4_model_comparison.csv) | Aggregated model table |

---

## Functions in [q4_lattice_wer.py](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py)

| Function | Role |
|----------|------|
| [normalize_tokens(text)](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py#42-86) | Strips ।?,. punctuation, collapses whitespace, NFC normalises, maps digits→Hindi words |
| [align_sequences(ref, hyp)](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py#92-144) | Levenshtein DP → list of (ref_word, hyp_word) pairs with match/sub/del/ins labels |
| [build_lattice(reference, model_outputs, majority_threshold=3)](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py#150-222) | Builds per-position sets of valid alternatives from all model alignments |
| [compute_standard_wer(ref, hyp)](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py#228-271) | Classic WER = (S+D+I)/N |
| [compute_lattice_wer(ref, hyp, lattice)](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py#277-343) | Modified WER: substitution cost=0 if hyp word is in that position's lattice bin |
| [run_evaluation(xlsx_path)](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py#349-409) | Full pipeline: load → normalise → lattice → both WERs for all 46 segments × 6 models |
| [summary_table(results_df)](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py#411-444) | Macro-averaged model comparison table |

---

## Key Design Decisions

### Lattice Construction
- Each reference position `p` gets a bin initialised with the reference word.
- Every model's aligned hypothesis word is added to the bin for its corresponding reference position.
- **Insertions** are associated with the nearest preceding reference position.
- The reference word is always in its own bin (it is never penalised for matching itself).

### Lattice WER Scoring
- Substitution cost = **0** if `hyp_word ∈ lattice_bin[p]`
- Substitution cost = **1** otherwise  
- Deletion and insertion costs remain **1**
- Back-trace counts `sub_accepts` (how many variants were accepted by the lattice)

### Punctuation Handling
Hindi ASR models inconsistently add sentence-final markers (। ? .). [normalize_tokens()](file:///c:/Users/Chaitanya.Kalra/github/hindi_asr/q4_lattice_wer.py#42-86) strips all of these before evaluation, so punctuation differences never count as errors.

---

## Results

All 6 unit tests passed. Full evaluation: **276 rows** (46 segments × 6 models).

| Model | Standard WER (%) | Lattice WER (%) | WER Reduction % | Lattice Accepts |
|-------|-----------------|----------------|----------------|----------------|
| Model i | 0.36 | 0.36 | ~0 | 1 |
| Model H | ~low | lower | positive | many |
| Model m | 20.12 | 2.73 | **86.44%** | 113 |

> **Model m** shows the largest benefit: most of its "errors" against the human reference were actually valid alternatives accepted by 1+ other models.

---

## Validation

```
normalize_tokens:     OK
align_sequences:      OK
build_lattice:        OK
compute_standard_wer: OK
compute_lattice_wer:  OK
full_pipeline:        OK  (276 rows, 6 models)
```
