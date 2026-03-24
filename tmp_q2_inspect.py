import json, pandas as pd, re
from collections import Counter

# ---- Read notebook structure ----
with open('q2-asr-cleanup.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
print()
for i, cell in enumerate(nb['cells']):
    kind = cell['cell_type']
    src = ''.join(cell['source'])
    print(f"[Cell {i}] {kind}: {src[:300]!r}")
    print()

# ---- Inspect the result CSVs ----
print("="*60)
print("q2_cleaned_predictions.csv")
df = pd.read_csv('resultsQ2/q2_cleaned_predictions.csv')
print(f"  Shape: {df.shape}")
print(f"  Columns: {df.columns.tolist()}")
print()

# Tag stats
if 'prediction_tagged' in df.columns:
    all_tags = []
    for v in df['prediction_tagged'].dropna():
        all_tags += re.findall(r'\[([A-Z_]+)\]', str(v))
    print(f"  Tag counts: {Counter(all_tags)}")
    tagged = df['prediction_tagged'].str.contains(r'\[[A-Z_]+\]', regex=True, na=False)
    print(f"  Rows with tags: {tagged.sum()} / {len(df)}")

# WER or other numeric cols
for col in df.columns:
    if df[col].dtype in ['float64','int64']:
        print(f"  {col}: mean={df[col].mean():.4f}, min={df[col].min():.4f}, max={df[col].max():.4f}")

print()
print("="*60)
print("q2_cleaned_predictions_fixed.csv")
df2 = pd.read_csv('resultsQ2/q2_cleaned_predictions_fixed.csv')
print(f"  Shape: {df2.shape}")
print(f"  Columns: {df2.columns.tolist()}")
for col in df2.columns:
    if df2[col].dtype in ['float64','int64']:
        print(f"  {col}: mean={df2[col].mean():.4f}")

# Sample rows
print()
print("First 2 rows (prediction_norm + prediction_tagged):")
for i, row in df.head(2).iterrows():
    print(f"  [{i}] norm: {str(row.get('prediction_norm',''))[:100]}")
    print(f"  [{i}] tagged: {str(row.get('prediction_tagged',''))[:100]}")
    print(f"  [{i}] cleaned: {str(row.get('prediction_cleaned',''))[:100]}")
    print()
