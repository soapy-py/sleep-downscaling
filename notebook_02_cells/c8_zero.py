# ===== Direction 3: zero the single critical weight, then train and watch what heals =====
# Zero the largest weight in layer 2's MLP output matrix (and, in one run, layer 3's too), train 300 steps
# on Wikipedia, and track the losses, the weight itself, and the signal in residual dimensions 490 and 62.
try:
    zc = {}
    for L in (2, 3):
        nm = f"model.layers.{L}.mlp.down_proj.weight"
        W = pretrained[nm]
        r, c = divmod(W.abs().argmax().item(), W.shape[1])
        zc[L] = (nm, r, c, W[r, c].item())

    @torch.no_grad()
    def zero_weights(layers):
        P = dict(model.named_parameters())
        for L in layers:
            nm, r, c, _ = zc[L]
            P[nm][r, c] = 0.0

    def track_heal():
        P = dict(model.named_parameters())
        out = {f"w_L{L}": P[nm][r, c].item() for L, (nm, r, c, _) in zc.items()}
        acts = act_stats(E_B[:5])
        for k, v in acts.items():
            if "all_dims" not in k:
                out[k + "_mean"] = v["mean"]
                out[k + "_first"] = v["first_token_mean"]
        return out

    # no training: cost of zeroing each weight alone and both together
    reset()
    zbase = passage_losses(E_B)
    for label, layers in (("zero L2 weight", (2,)), ("zero L3 weight", (3,)), ("zero both", (2, 3))):
        reset()
        zero_weights(layers)
        d, lo, hi = boot_ci(passage_losses(E_B), zbase)
        print(f"{label}: wikitext {d:+.4f} [{lo:.4f}, {hi:.4f}]  (original values "
              + ", ".join(f"L{L} {zc[L][3]:+.4f}" for L in layers) + ")")

    _saved_steps = EVAL_STEPS
    EVAL_STEPS = EVAL_STEPS | {5, 10, 50}          # a few early checkpoints to see how fast it heals
    try:
        zruns = [("none_track", (), 0)] + [("zeroL2", (2,), s) for s in (0, 1, 2)] + [("zeroL2L3", (2, 3), 0)]
        for cname, layers, seed in zruns:
            key = f"{cname}_s{seed}"
            if key in po_logs:
                continue
            reset()
            zero_weights(layers)
            p = train_x(C_B, N_STEPS, seed + 1000, track=track_heal)
            po_logs[key] = p
            json.dump(po_logs, open(PO_PATH, "w"))
            show(key, p, ("probe", "general", "code", "biomed"))
            print("   weights:", [(e["step"], round(e["w_L2"], 5), round(e["w_L3"], 5)) for e in p])
    finally:
        EVAL_STEPS = _saved_steps
    reset()
    print("zero-weight runs finished:", len(po_logs), "runs in", PO_PATH)
except Exception:
    traceback.print_exc()
