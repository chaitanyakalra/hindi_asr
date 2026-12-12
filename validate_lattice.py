"""Validate lattice_wer.py from within the project directory."""
import sys, traceback

from lattice_wer import (
    normalize_tokens, align_sequences, build_lattice,
    compute_standard_wer, compute_lattice_wer, run_evaluation, summary_table
)

errors = []

# Test 1: normalize
try:
    t = normalize_tokens("आने वाली चुनौतियों का इंतजार करना।")
    assert t == ['आने', 'वाली', 'चुनौतियों', 'का', 'इंतजार', 'करना'], repr(t)
    t2 = normalize_tokens("कितने 14 साल")
    assert 'चौदह' in t2, repr(t2)
    print("normalize_tokens: OK")
except Exception as e:
    errors.append(("normalize_tokens", e)); print(f"normalize_tokens: FAIL {e}")

# Test 2: align
try:
    ref = ['a','b','c']; hyp = ['a','x','c']
    al = align_sequences(ref, hyp)
    assert ('b','x') in al, repr(al)
    print("align_sequences: OK")
except Exception as e:
    errors.append(("align_sequences", e)); print(f"align_sequences: FAIL {e}")

# Test 3: build_lattice
try:
    ref = ['आने','वाली']
    lat = build_lattice(ref, {'M1': ['आना','वाली'], 'M2': ['आने','वाली']})
    assert 'आना' in lat[0], repr(lat[0])
    print("build_lattice: OK")
except Exception as e:
    errors.append(("build_lattice", e)); traceback.print_exc(); print(f"build_lattice: FAIL {e}")

# Test 4: std WER
try:
    s = compute_standard_wer(['a','b','c'], ['a','x','c'])
    assert abs(s['wer'] - 1/3) < 0.01, repr(s)
    print("compute_standard_wer: OK")
except Exception as e:
    errors.append(("standard_wer", e)); print(f"compute_standard_wer: FAIL {e}")

# Test 5: lattice WER with accepted variant
try:
    ref2 = ['आने','वाली','चुनौतियों']
    hyp2 = ['आना','वाली','चुनौतियों']
    lat2 = [{'आने','आना'}, {'वाली'}, {'चुनौतियों'}]
    lw = compute_lattice_wer(ref2, hyp2, lat2)
    assert lw['sub_accepts'] == 1, repr(lw)
    assert lw['wer'] == 0.0, repr(lw['wer'])
    print("compute_lattice_wer: OK")
except Exception as e:
    errors.append(("lattice_wer", e)); traceback.print_exc(); print(f"compute_lattice_wer: FAIL {e}")

# Test 6: full pipeline
try:
    results = run_evaluation('evaluation_data.xlsx', majority_threshold=3)
    assert len(results) == 276, f"Expected 276 rows, got {len(results)}"
    summ = summary_table(results)
    assert len(summ) == 6, f"Expected 6 models, got {len(summ)}"
    print("full_pipeline: OK  (276 rows, 6 models)")
except Exception as e:
    errors.append(("full_pipeline", e)); traceback.print_exc(); print(f"full_pipeline: FAIL {e}")

print()
if not errors:
    print("All tests passed!")
else:
    print(f"{len(errors)} test(s) FAILED.")
    sys.exit(1)

# Print final table
from lattice_wer import run_evaluation, summary_table
results = run_evaluation('evaluation_data.xlsx')
summ = summary_table(results)
print()
print("=== Final Model Comparison Table ===")
print(summ.to_string(index=False))
