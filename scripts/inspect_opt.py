import torch, sys
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print("scaler:", ck["scaler_state_dict"])
st = ck["optimizer_state_dict"]["state"]
print("params with state:", len(st))
ks = sorted(st.keys())
for i in ks[-4:] + ks[:2]:
    s = st[i]
    print(i, "step=", s.get("step"), "exp_avg_norm=%.3e" % s["exp_avg"].float().norm(), "exp_avg_sq_norm=%.3e" % s["exp_avg_sq"].float().norm())
print(ck["optimizer_state_dict"]["param_groups"][0])
