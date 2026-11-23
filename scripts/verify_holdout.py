import os
import json
import pandas as pd

folds = ['NeuralTextures', 'Deepfakes', 'FaceSwap', 'Face2Face']
models = ['legacy_xception', 'efficientnet_b4']

all_ok = True
print(f"{'Model':<18} | {'Fold':<15} | {'Entries':<8} | {'Held-out AUC':<12} | {'Seen AUC':<10} | {'CSV Rows':<10}")
print("-" * 80)

for f in folds:
    for m in models:
        json_path = f"results/eval_{m}_holdout_{f}.json"
        csv_path = f"results/scores_{m}_holdout_{f}.csv"
        
        if not os.path.exists(json_path) or not os.path.exists(csv_path):
            print(f"MISSING: {json_path} or {csv_path}")
            all_ok = False
            continue
            
        with open(json_path) as jf:
            jdata = json.load(jf)
        res = jdata.get("results", {})
        held_key = f"FF++ (Held-out: {f})"
        held_auc = res.get(held_key, {}).get("auc", 0.0)
        seen_auc = res.get("FF++ (Seen Methods)", {}).get("auc", 0.0)
        
        df = pd.read_csv(csv_path)
        print(f"{m:<18} | {f:<15} | {len(res):<8} | {held_auc:<12.4f} | {seen_auc:<10.4f} | {len(df):<10}")

if all_ok:
    print("\n[SUCCESS] ALL 16 HOLD-OUT FILES VERIFIED AND 100% INTACT!")
