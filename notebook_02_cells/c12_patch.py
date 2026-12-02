# ===== Patching test (2 Dec): is the channel-62 signal the whole story? =====
# Runs after the FOLLOW-UP TESTS cell. No training. Uses its model, data and helpers.
import numpy as np, traceback, torch
try:
    PATCH = {"vals": None, "dim": 62, "first_only": False}
    def _patch_hook(mod, inp, out):
        if PATCH["vals"] is None:
            return out
        hs = out[0] if isinstance(out, tuple) else out
        v = PATCH["vals"].to(hs.dtype)
        if PATCH["first_only"]:
            hs[0, 0, PATCH["dim"]] = v[0]
        else:
            hs[0, :, PATCH["dim"]] = v
        return out

    @torch.no_grad()
    def stream_after_L3(passages, dim):
        """Value of one residual channel at the output of layer 3, every token, one tensor per passage."""
        model.eval(); outv = []; grab = {}
        def _rec(mod, inp, out):
            grab["v"] = (out[0] if isinstance(out, tuple) else out)[0, :, dim].detach().clone()
        h = model.model.layers[3].register_forward_hook(_rec)
        try:
            for t in passages:
                ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
                model(ids); outv.append(grab["v"])
        finally:
            h.remove()
        return outv

    @torch.no_grad()
    def patched_losses(passages, vals, dim, first_only):
        """Per-passage losses with channel `dim` after layer 3 overwritten by `vals`."""
        model.eval(); rows = []
        h = model.model.layers[3].register_forward_hook(_patch_hook)
        try:
            for t, v in zip(passages, vals):
                ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
                PATCH.update(vals=v, dim=dim, first_only=first_only)
                n = ids.shape[1] - 1
                rows.append((model(ids, labels=ids).loss.item() * n, n))
        finally:
            PATCH["vals"] = None; h.remove()
        return np.array(rows, dtype=np.float64)

    res = {}
    def rec(name, pl):
        d, lo, hi = boot_ci(pl, base_pl)
        res[name] = {"d": d, "lo": lo, "hi": hi}
        print(f"PATCH {name:46s} dloss {d:+.4f} [{lo:.4f},{hi:.4f}]")

    reset()
    clean62, clean490 = stream_after_L3(E_B, 62), stream_after_L3(E_B, 490 if model.config.hidden_size > 490 else 5)
    CTRL = 490 if model.config.hidden_size > 490 else 5
    rec("clean model, patched with its own values", patched_losses(E_B, clean62, 62, False))   # must be 0
    states = {"both": [CRIT[2], CRIT[3]], "L2 only": [CRIT[2]]}
    dam62 = {}
    for sname, pairs in states.items():
        reset(); zero_at(pairs)
        dam62[sname] = stream_after_L3(E_B, 62)
        rec(f"{sname} zeroed, no patch", passage_losses(E_B))
        rec(f"{sname} zeroed + clean ch62, all tokens", patched_losses(E_B, clean62, 62, False))
        rec(f"{sname} zeroed + clean ch62, first token", patched_losses(E_B, clean62, 62, True))
        rec(f"{sname} zeroed + clean ch{CTRL} (control)", patched_losses(E_B, clean490, CTRL, False))
    reset()
    for sname in states:
        rec(f"clean model + ch62 from '{sname}', all tokens", patched_losses(E_B, dam62[sname], 62, False))
        rec(f"clean model + ch62 from '{sname}', first token", patched_losses(E_B, dam62[sname], 62, True))
    reset()
    fu["patching"] = res; fu_save()
    print("PATCHING FINISHED")
except Exception:
    traceback.print_exc()
