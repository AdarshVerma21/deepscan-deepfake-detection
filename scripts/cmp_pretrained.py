import sys, torch, timm
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["model_state_dict"]
m = timm.create_model("convnext_tiny", pretrained=True, num_classes=1)
ref = m.state_dict()
tot = 0
for k in list(ref.keys())[:-2]:
    if k in ck and ck[k].dtype.is_floating_point:
        d = (ck[k].float() - ref[k].float()).norm() / (ref[k].float().norm() + 1e-12)
        tot += 1
        if tot % 25 == 1:
            print(k, "rel_change=%.4f" % d)
print("head.norm.weight pretrained mean:", ref["head.norm.weight"].mean().item())
