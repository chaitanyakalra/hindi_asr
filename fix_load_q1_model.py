# ── CELL 7 TOP: Load model from Q1 kernel output ─────────────────
# The fine-tuned model is saved in the Q1 kernel output dataset.
# We download it using the Kaggle API directly inside the notebook.

import os, subprocess, json
from pathlib import Path

WORK_DIR    = Path('/kaggle/working')
RESULTS_DIR = WORK_DIR / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

Q1_OUTPUT_DIR = WORK_DIR / 'q1_outputs'
Q1_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Step 1: Download Q1 kernel outputs via Kaggle API ────────────
print('Downloading Q1 kernel outputs from chaitanykalra/q1-josh-talks...')

result = subprocess.run(
    ['kaggle', 'kernels', 'output', 'chaitanykalra/q1-josh-talks', '-p', str(Q1_OUTPUT_DIR)],
    capture_output=True, text=True
)
print(result.stdout)
if result.returncode != 0:
    print('stderr:', result.stderr)
    raise RuntimeError('Kaggle API download failed. Check your kaggle.json credentials are set up.')

# ── Step 2: Show what was downloaded ─────────────────────────────
print('\nDownloaded files:')
for p in sorted(Q1_OUTPUT_DIR.rglob('*')):
    size = p.stat().st_size if p.is_file() else 0
    print(f'  {p.relative_to(Q1_OUTPUT_DIR)}  ({size:,} bytes)' if p.is_file() else f'  {p.relative_to(Q1_OUTPUT_DIR)}/')

# ── Step 3: Find best model directory ────────────────────────────
best_dir = None

# Common save locations the Q1 trainer might have used
candidates = [
    Q1_OUTPUT_DIR / 'whisper-small-hi' / 'best',
    Q1_OUTPUT_DIR / 'best',
    Q1_OUTPUT_DIR / 'whisper-small-hi',
]

# Also check for any checkpoint-NNN folders
for ckpt in sorted(Q1_OUTPUT_DIR.rglob('checkpoint-*')):
    if ckpt.is_dir():
        candidates.append(ckpt)

for candidate in candidates:
    if candidate.exists() and (candidate / 'config.json').exists():
        best_dir = candidate
        print(f'\n✅ Fine-tuned model found at: {best_dir}')
        break

if best_dir is None:
    # Last resort: find any directory containing config.json
    configs = list(Q1_OUTPUT_DIR.rglob('config.json'))
    if configs:
        best_dir = configs[0].parent
        print(f'\n✅ Found model via config.json at: {best_dir}')
    else:
        print('\n❌ No model checkpoint found in Q1 outputs.')
        print('Make sure the Q1 notebook saved the model and the kernel has finished running.')
        raise FileNotFoundError('Fine-tuned model not found in Q1 kernel output.')

# ── Step 4: Also locate Q1 prediction CSVs if available ──────────
q1_baseline_preds = None
q1_ft_preds       = None

for f in Q1_OUTPUT_DIR.rglob('baseline_predictions.csv'):
    q1_baseline_preds = f
    print(f'Q1 baseline predictions: {f}')
for f in Q1_OUTPUT_DIR.rglob('finetuned_predictions.csv'):
    q1_ft_preds = f
    print(f'Q1 fine-tuned predictions: {f}')
