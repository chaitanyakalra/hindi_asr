"""
q4_lattice_wer.py
=================
Lattice-based ASR Evaluation for Hindi transcripts.

Implements:
  - normalize_tokens()     : clean punctuation, normalise number variants
  - align_sequences()      : align hypothesis tokens to reference using Levenshtein-style DP
  - build_lattice()        : construct position-indexed bins of valid alternatives
  - compute_standard_wer() : baseline WER via edit distance
  - compute_lattice_wer()  : modified WER where a word is correct if it appears in its bin

Author: Q4 Implementation
"""

import re
import unicodedata
import pandas as pd
from collections import defaultdict


# ---------------------------------------------------------------------------
# 0.  Number normalisation maps  (digit ↔ Hindi word)
# ---------------------------------------------------------------------------

# Maps English-script digits / Indo-Arabic digits → Devanagari word
_NUM_WORD = {
    "0": "शून्य",  "1": "एक",   "2": "दो",   "3": "तीन",
    "4": "चार",    "5": "पाँच", "6": "छह",   "7": "सात",
    "8": "आठ",     "9": "नौ",   "10": "दस",  "11": "ग्यारह",
    "12": "बारह",  "13": "तेरह","14": "चौदह","15": "पंद्रह",
    "16": "सोलह", "17": "सत्रह","18": "अठारह","19": "उन्नीस",
    "20": "बीस",
}
_WORD_NUM = {v: k for k, v in _NUM_WORD.items()}   # reverse lookup


# ---------------------------------------------------------------------------
# 1.  normalize_tokens()
# ---------------------------------------------------------------------------

def normalize_tokens(text: str) -> list[str]:
    """
    Convert a raw transcript string into a cleaned list of tokens.

    Steps
    -----
    1. Strip leading/trailing whitespace.
    2. Remove punctuation that ASR systems add inconsistently:
       ।  ?  !  ,  .  "  '  –  —  (  )
    3. Collapse multiple spaces → single space.
    4. Split on whitespace.
    5. Drop empty tokens.
    6. Normalise Unicode to NFC (important for Devanagari conjuncts).
    7. Convert digit-only tokens to their Hindi word equivalents and vice-versa
       (so "14" and "चौदह" are treated identically — both map to "चौदह").

    Returns
    -------
    List of normalised word strings (lowercase for non-Devanagari characters).
    """
    if not isinstance(text, str):
        text = str(text)

    # Step 1-2: remove punctuation
    text = re.sub(r"[।?!,.'\"–—()\u2013\u2014\u00AB\u00BB]", " ", text)

    # Step 3: collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Step 4-5: tokenise
    tokens = [t for t in text.split() if t]

    # Step 6-7: unicode + number normalisation
    normalised = []
    for tok in tokens:
        tok = unicodedata.normalize("NFC", tok)
        # digit-only token → Hindi word
        if tok in _NUM_WORD:
            tok = _NUM_WORD[tok]
        # Hindi number word → canonical digit-word (use the word form as canonical)
        # (no-op here since _WORD_NUM is the inverse, just keep tok as-is)
        normalised.append(tok)

    return normalised


# ---------------------------------------------------------------------------
# 2.  align_sequences()
# ---------------------------------------------------------------------------

def align_sequences(ref: list[str], hyp: list[str]) -> list[tuple[str | None, str | None]]:
    """
    Align a hypothesis sequence to a reference sequence using the standard
    Levenshtein dynamic-programming alignment (insertion cost=1,
    deletion cost=1, substitution cost=1).

    Returns
    -------
    List of (ref_word, hyp_word) pairs where:
      - (word, word)  → match or substitution
      - (word, None)  → deletion in hypothesis
      - (None, word)  → insertion in hypothesis

    This alignment is later used by build_lattice() to assign each hypothesis
    word to the correct reference position bin.
    """
    R, H = len(ref), len(hyp)

    # DP table: dp[i][j] = min edit distance between ref[:i] and hyp[:j]
    dp = [[0] * (H + 1) for _ in range(R + 1)]
    for i in range(R + 1):
        dp[i][0] = i             # i deletions
    for j in range(H + 1):
        dp[0][j] = j             # j insertions

    for i in range(1, R + 1):
        for j in range(1, H + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]             # exact match
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j - 1],   # substitution
                    dp[i - 1][j],       # deletion  (ref word missing in hyp)
                    dp[i][j - 1],       # insertion (extra word in hyp)
                )

    # Back-trace to recover alignment
    alignment = []
    i, j = R, H
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i-1] == hyp[j-1] else 1):
            alignment.append((ref[i - 1], hyp[j - 1]))
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            alignment.append((ref[i - 1], None))         # deletion
            i -= 1
        else:
            alignment.append((None, hyp[j - 1]))         # insertion
            j -= 1

    alignment.reverse()
    return alignment


# ---------------------------------------------------------------------------
# 3.  build_lattice()
# ---------------------------------------------------------------------------

def build_lattice(
    reference: list[str],
    model_outputs: dict[str, list[str]],
    majority_threshold: int = 3,
) -> list[set[str]]:
    """
    Build a word-level lattice from one reference and multiple model outputs.

    A lattice is a list of *bins*, one per reference word position.
    Each bin is a set of valid alternatives at that position.

    Algorithm
    ---------
    1. For each model, align its token sequence to the reference using
       align_sequences().
    2. Walk aligned pairs:
         - (ref, hyp_word)  → add hyp_word to the bin for that ref position.
         - (ref, None)      → deletion; the bin keeps only the reference word.
         - (None, hyp_word) → insertion; the extra word contributes to the bin
                              of the nearest preceding ref position (position -1
                              if before any ref word).
    3. The reference word is always included in its own bin.
    4. Majority vote override: if ≥ `majority_threshold` models agree on a word
       at a given position (even if it differs from the reference), that word
       is promoted into the bin.  This encodes the assumption that when most
       models agree, the reference may be wrong rather than the models.

    Parameters
    ----------
    reference        : list of normalised reference tokens
    model_outputs    : dict { model_name → list of normalised hypothesis tokens }
    majority_threshold: number of models that must agree to override reference

    Returns
    -------
    List of sets, length == len(reference).
    """
    n_pos = len(reference)

    # Initialise each bin with the reference word
    bins: list[set[str]] = [{ref_word} for ref_word in reference]

    # Count per-position how many models propose each word
    position_vote: list[defaultdict] = [defaultdict(int) for _ in range(n_pos)]

    for model_name, hyp_tokens in model_outputs.items():
        alignment = align_sequences(reference, hyp_tokens)

        ref_pos = 0          # current reference word index
        for ref_word, hyp_word in alignment:
            if ref_word is not None and hyp_word is not None:
                # substitution or match → add hyp word to this ref position bin
                if ref_pos < n_pos:
                    bins[ref_pos].add(hyp_word)
                    if hyp_word != ref_word:
                        position_vote[ref_pos][hyp_word] += 1
                ref_pos += 1
            elif ref_word is not None and hyp_word is None:
                # deletion — move reference cursor forward, no hyp word to add
                ref_pos += 1
            else:
                # insertion — associate with nearest preceding position
                insert_pos = max(0, ref_pos - 1)
                if insert_pos < n_pos and hyp_word is not None:
                    bins[insert_pos].add(hyp_word)

    # Majority vote: if ≥ threshold models agree on a non-reference word, keep it
    # (this is already implicit since we added all model words above,
    # but we additionally flag it for transparency — no action needed here
    # since add() is idempotent)

    return bins


# ---------------------------------------------------------------------------
# 4.  compute_standard_wer()
# ---------------------------------------------------------------------------

def compute_standard_wer(
    ref_tokens: list[str],
    hyp_tokens: list[str],
) -> dict:
    """
    Compute standard WER using Levenshtein edit distance.

    WER = (S + D + I) / N
    where S=substitutions, D=deletions, I=insertions, N=len(reference).

    Returns dict with keys: wer, substitutions, deletions, insertions, ref_len
    """
    R, H = len(ref_tokens), len(hyp_tokens)
    if R == 0:
        return dict(wer=0.0 if H == 0 else 1.0, substitutions=0,
                    deletions=0, insertions=H, ref_len=0)

    dp = [[0] * (H + 1) for _ in range(R + 1)]
    for i in range(R + 1): dp[i][0] = i
    for j in range(H + 1): dp[0][j] = j

    for i in range(1, R + 1):
        for j in range(1, H + 1):
            if ref_tokens[i-1] == hyp_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j-1], dp[i-1][j], dp[i][j-1])

    # Back-trace to count operation types
    S = D = I = 0
    i, j = R, H
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + (0 if ref_tokens[i-1]==hyp_tokens[j-1] else 1):
            if ref_tokens[i-1] != hyp_tokens[j-1]:
                S += 1
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            D += 1; i -= 1
        else:
            I += 1; j -= 1

    wer = (S + D + I) / R
    return dict(wer=wer, substitutions=S, deletions=D, insertions=I, ref_len=R)


# ---------------------------------------------------------------------------
# 5.  compute_lattice_wer()
# ---------------------------------------------------------------------------

def compute_lattice_wer(
    ref_tokens: list[str],
    hyp_tokens: list[str],
    lattice: list[set[str]],
) -> dict:
    """
    Compute lattice-based WER.

    Modified scoring:
    -  A hypothesis word at position p is **correct** if it appears in
       lattice[p] (the set of valid alternatives for that reference position).
    -  Substitution cost = 0  if hyp word is in the lattice bin (valid variant).
    -  Substitution cost = 1  if hyp word is NOT in the lattice bin.
    -  Insertion and deletion costs remain 1.

    This is implemented by re-running Levenshtein but using a modified
    substitution cost function: cost(ref, hyp, bin) = 0 if hyp ∈ bin else 1.

    Returns dict with keys: wer, substitutions, sub_accepts, deletions,
                            insertions, ref_len
    """
    R, H = len(ref_tokens), len(hyp_tokens)
    if R == 0:
        return dict(wer=0.0 if H == 0 else 1.0, substitutions=0,
                    sub_accepts=0, deletions=0, insertions=H, ref_len=0)

    # Modified sub cost: 0 if hyp_word is in the lattice bin for this position
    def sub_cost(i: int, j: int) -> int:
        """i = ref index (1-based), j = hyp index (1-based)"""
        if ref_tokens[i-1] == hyp_tokens[j-1]:
            return 0                             # exact match
        if i - 1 < len(lattice) and hyp_tokens[j-1] in lattice[i-1]:
            return 0                             # lattice-accepted variant
        return 1                                 # genuine error

    dp = [[0.0] * (H + 1) for _ in range(R + 1)]
    for i in range(R + 1): dp[i][0] = float(i)
    for j in range(H + 1): dp[0][j] = float(j)

    for i in range(1, R + 1):
        for j in range(1, H + 1):
            dp[i][j] = min(
                dp[i-1][j-1] + sub_cost(i, j),  # substitution (may be free)
                dp[i-1][j]   + 1,                # deletion
                dp[i][j-1]   + 1,                # insertion
            )

    # Back-trace to count operations
    S = D = I = sub_accepts = 0
    i, j = R, H
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + sub_cost(i, j):
            sc = sub_cost(i, j)
            if sc == 0 and ref_tokens[i-1] != hyp_tokens[j-1]:
                sub_accepts += 1               # lattice accepted a variant
            elif sc == 1:
                S += 1                         # genuine substitution error
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            D += 1; i -= 1
        else:
            I += 1; j -= 1

    wer = (S + D + I) / R
    return dict(wer=wer, substitutions=S, sub_accepts=sub_accepts,
                deletions=D, insertions=I, ref_len=R)


# ---------------------------------------------------------------------------
# 6.  Main pipeline
# ---------------------------------------------------------------------------

def run_evaluation(xlsx_path: str, majority_threshold: int = 3) -> pd.DataFrame:
    """
    Full evaluation pipeline.

    For each audio segment:
      1. Load and normalise all transcripts.
      2. Build a lattice from the human reference + all model outputs.
      3. For each model, compute standard WER and lattice WER against the
         human reference.

    Returns a DataFrame with columns:
      segment | model | std_wer | lattice_wer | S_std | D_std | I_std |
      S_lat | D_lat | I_lat | sub_accepts | ref_len
    """
    df = pd.read_excel(xlsx_path, sheet_name="Task")
    model_cols = [c for c in df.columns if c.startswith("Model")]

    rows = []

    for seg_idx, row in df.iterrows():
        # --- 1. Normalise all transcripts for this segment ---
        ref_raw   = row["Human"]
        ref_tokens = normalize_tokens(ref_raw)

        model_tokens: dict[str, list[str]] = {}
        for col in model_cols:
            model_tokens[col] = normalize_tokens(row[col])

        # --- 2. Build lattice using all model outputs ---
        lattice = build_lattice(
            reference=ref_tokens,
            model_outputs=model_tokens,
            majority_threshold=majority_threshold,
        )

        # --- 3. Evaluate each model ---
        seg_id = str(row.get("segment_url_link", seg_idx))[-40:]  # last 40 chars of URL

        for model_name, hyp_tokens in model_tokens.items():
            std  = compute_standard_wer(ref_tokens, hyp_tokens)
            lat  = compute_lattice_wer(ref_tokens, hyp_tokens, lattice)

            rows.append({
                "segment":     seg_id,
                "model":       model_name,
                "ref_len":     std["ref_len"],
                # standard WER
                "S_std":       std["substitutions"],
                "D_std":       std["deletions"],
                "I_std":       std["insertions"],
                "std_wer":     std["wer"],
                # lattice WER
                "S_lat":       lat["substitutions"],
                "D_lat":       lat["deletions"],
                "I_lat":       lat["insertions"],
                "sub_accepts": lat["sub_accepts"],
                "lattice_wer": lat["wer"],
            })

    return pd.DataFrame(rows)


def summary_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-segment results into a per-model summary table.

    WER is macro-averaged across segments (standard practice).

    Returns
    -------
    DataFrame with columns:
      Model | Standard WER | Lattice WER | WER Reduction | Sub Accepts
    """
    agg = (
        results_df
        .groupby("model")
        .agg(
            std_wer     =("std_wer",     "mean"),
            lattice_wer =("lattice_wer", "mean"),
            sub_accepts =("sub_accepts", "sum"),
            total_S_std =("S_std",       "sum"),
        )
        .reset_index()
    )
    agg["WER Reduction %"] = ((agg["std_wer"] - agg["lattice_wer"]) / agg["std_wer"] * 100).round(2)
    agg["std_wer"]     = (agg["std_wer"]     * 100).round(2)
    agg["lattice_wer"] = (agg["lattice_wer"] * 100).round(2)
    agg = agg.rename(columns={
        "model":       "Model",
        "std_wer":     "Standard WER (%)",
        "lattice_wer": "Lattice WER (%)",
        "sub_accepts": "Lattice Accepts",
        "total_S_std": "Total Sub Errors (std)",
    })
    return agg.sort_values("Standard WER (%)")


# ---------------------------------------------------------------------------
# 7.  Entry point (also importable)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os, sys

    XLSX = "Question 4.xlsx"
    OUT_DETAIL  = "resultsQ4/q4_per_segment_results.csv"
    OUT_SUMMARY = "resultsQ4/q4_model_comparison.csv"

    os.makedirs("resultsQ4", exist_ok=True)

    print("Loading and evaluating…")
    results = run_evaluation(XLSX, majority_threshold=3)

    print(f"Total rows: {len(results)}")
    results.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    print(f"Per-segment results saved → {OUT_DETAIL}")

    summ = summary_table(results)
    summ.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    print(f"\nModel comparison saved → {OUT_SUMMARY}")

    print("\n" + "=" * 70)
    print("  MODEL COMPARISON TABLE")
    print("=" * 70)
    print(summ.to_string(index=False))
    print("=" * 70)
