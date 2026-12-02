# ===== Step 1: cap_spare in the probe-only loop, plus tracking the two largest weights after capping =====
try:
    coords = {}
    for L in (2, 3):
        nm = f"model.layers.{L}.mlp.down_proj.weight"
        W = pretrained[nm]
        r, c = divmod(W.abs().argmax().item(), W.shape[1])
        coords[L] = (nm, r, c, W[r, c].item())
        print(f"largest weight in layer {L} down_proj: row {r}, col {c}, value {W[r, c].item():.4f}")

    def track_weights():
        P = dict(model.named_parameters())
        return {f"w_L{L}": P[nm][r, c].item() for L, (nm, r, c, _) in coords.items()}

    step1 = [(f"cap_spare_{g}", "cap_spare", g, s, None) for s in (0, 1, 2) for g in (0.999, 0.9)]
    step1 += [("cap_0.999_wlog", "cap", 0.999, 0, track_weights)]
    for cname, shape, g, seed, trk in step1:
        key = f"{cname}_s{seed}"
        if key in po_logs:
            continue
        reset()
        spared = shape_shrink(shape, g)
        p = train_x(C_B, N_STEPS, seed + 1000, track=trk)
        po_logs[key] = p
        json.dump(po_logs, open(PO_PATH, "w"))
        print("spared weights:", spared)
        show(key, p, ("probe", "general", "code", "biomed"))
    reset()
    print("step 1 finished:", len(po_logs), "runs in", PO_PATH)
except Exception:
    traceback.print_exc()
