import json
with open('q2-asr-cleanup.ipynb', encoding='utf-8') as f:
    nb = json.load(f)
for i, cell in enumerate(nb['cells']):
    kind = cell['cell_type']
    src = ''.join(cell['source'])
    print(f'=== Cell {i} [{kind}] ===')
    print(src[:1500])
    print()
