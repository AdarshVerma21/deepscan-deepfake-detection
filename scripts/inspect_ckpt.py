import sys, torch
p = sys.argv[1]
ck = torch.load(p, map_location="cpu", weights_only=False)
print("top-level keys:", list(ck.keys())[:15] if isinstance(ck, dict) else type(ck))
for k in ("epoch", "best_auc", "val_auc", "best_val_auc", "val_loss", "history"):
    if isinstance(ck, dict) and k in ck:
        print(k, "=", ck[k])
sd = ck.get("model_state_dict", ck.get("state_dict", ck.get("model", ck))) if isinstance(ck, dict) else ck
ks = list(sd.keys())
print("num tensors:", len(ks))
print("first 3:", ks[:3])
print("last 6:", ks[-6:])
for k in ks[-4:]:
    t = sd[k].float()
    print(k, tuple(t.shape), "mean=%.5f std=%.5f" % (t.mean(), t.std() if t.numel() > 1 else 0))
