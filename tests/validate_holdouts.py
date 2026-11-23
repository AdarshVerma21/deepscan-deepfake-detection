import json
import csv
from pathlib import Path

results_dir = Path("results")
existing_evals = list(results_dir.glob("eval_*_holdout_*.json"))
existing_scores = list(results_dir.glob("scores_*_holdout_*.csv"))

print("=== VALIDATING EXISTING EVAL JSONs ===")
for ep in sorted(existing_evals):
    with open(ep, "r", encoding="utf-8") as f:
        data = json.load(f)
    n_entries = len(data)
    ok = (n_entries == 7)
    status = "VALID" if ok else f"INVALID (expected 7, got {n_entries})"
    print(f"{ep.name}: {n_entries} entries -> {status}")
    if not ok:
        print("  Keys:", list(data.keys()))

print("\n=== VALIDATING EXISTING SCORES CSVs ===")
for sp in sorted(existing_scores):
    with open(sp, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]
    n_val = len(val_rows)
    n_test = len(test_rows)
    test_ok = (n_test == 698)
    val_ok = (n_val < 694)
    status = "VALID" if (test_ok and val_ok) else "INVALID"
    print(f"{sp.name}: test={n_test} (expected 698), val={n_val} (expected <694) -> {status}")
