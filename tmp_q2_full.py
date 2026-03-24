import json, pandas as pd, re
from collections import Counter

with open('q2-asr-cleanup.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

# Print each cell source fully (no wrapping)
for i, cell in enumerate(nb['cells']):
    kind = cell['cell_type']
    src = ''.join(cell['source'])
    print(f"\n{'='*60}")
    print(f"CELL {i} [{kind}]")
    print('='*60)
    print(src)
