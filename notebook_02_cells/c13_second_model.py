# ===== Second model, no training: do critical weights and a critical channel exist in Qwen2.5-1.5B? =====
# Runs after the FOLLOW-UP TESTS cell. Parks the 0.5B model in regular memory and puts it back at the end.
import numpy as np, traceback, gc, time, itertools
_small = (model.to("cpu"), tok, BASE)
try:
    model = None; gc.collect(); torch.cuda.empty_cache()
    name2 = "Qwen/Qwen2.5-1.5B"
    tok = AutoTokenizer.from_pretrained(name2)
    model = AutoModelForCausalLM.from_pretrained(name2, dtype=torch.float32).to(DEV)
    BASE = get_state()
    nL, H = len(model.model.layers), model.config.hidden_size
    base2 = passage_losses(E_B)
    sm = {"model": name2, "layers": nL, "hidden": H, "baseline": mean_loss(base2)}
    print("loaded", name2, "| layers", nL, "| hidden", H, "| baseline wikitext", round(sm["baseline"], 4))
    SM_PATH = f"{OUT}/second_model_qwen25_1.5B.json"
    wname = lambda L: f"model.layers.{L}.mlp.down_proj.weight"

    @torch.no_grad()
    def setw(pairs, zero):
        P = dict(model.named_parameters())
        for L, r, c in pairs:
            P[wname(L)][r, c] = 0.0 if zero else BASE[wname(L)][r, c].item()
    def cost(pairs):
        setw(pairs, True)
        try:
            return boot_ci(passage_losses(E_B), base2)
        finally:
            setw(pairs, False)

    # 1. the largest weight in each layer's MLP output matrix, zeroed alone
    top = {}
    for L in range(nL):
        W = BASE[wname(L)]
        r, c = divmod(W.abs().argmax().item(), W.shape[1])
        top[L] = (L, r, c)
    single = {}
    for L in range(nL):
        d, lo, hi = cost([top[L]])
        single[L] = d
        print(f"S1 layer {L:2d} largest weight [{top[L][1]},{top[L][2]}] = {BASE[wname(L)][top[L][1], top[L][2]].item():+.3f}  dloss {d:+.4f} [{lo:.4f},{hi:.4f}]")
    sm["single"] = {str(L): {"row": top[L][1], "col": top[L][2], "value": BASE[wname(L)][top[L][1], top[L][2]].item(), "d": single[L]} for L in range(nL)}
    json.dump(sm, open(SM_PATH, "w"), indent=1)

    # 2. pairs among the four most costly layers: is any pair more than the sum?
    cand = sorted(range(nL), key=lambda L: -single[L])[:4]
    pairs = []
    for A, Bq in itertools.combinations(sorted(cand), 2):
        d, lo, hi = cost([top[A], top[Bq]])
        s_ = single[A] + single[Bq]
        pairs.append({"A": A, "B": Bq, "d": d, "lo": lo, "hi": hi, "sum": s_})
        print(f"S2 layers {A:2d}+{Bq:2d} (rows {top[A][1]},{top[Bq][1]})  both {d:+.4f} [{lo:.4f},{hi:.4f}]  sum of singles {s_:+.4f}  ratio {d / s_ if abs(s_) > 1e-6 else float('nan'):.2f}")
    sm["pairs"] = pairs
    json.dump(sm, open(SM_PATH, "w"), indent=1)

    # 3 and 4. the worst pair: what it writes into its channel, and patching that channel
    worst = max(pairs, key=lambda x: x["d"])
    A, Bq = worst["A"], worst["B"]
    ch = top[A][1] if single[A] >= single[Bq] else top[Bq][1]
    ctrl = (ch + 1) % H
    K = max(A, Bq)                                   # read and patch the stream at the output of this layer
    print(f"worst pair: layers {A} and {Bq} | channel {ch} | control channel {ctrl} | stream read after layer {K}")

    @torch.no_grad()
    def grab(passages, dims):
        """First-token MLP writes of layers A and Bq into `ch`, and every-token stream values after layer K for dims."""
        model.eval(); g = {}; out = {"wA": [], "wB": [], "stream": {d: [] for d in dims}}
        hs_ = [model.model.layers[A].mlp.register_forward_hook(lambda m, i, o: g.__setitem__("a", o.detach())),
               model.model.layers[Bq].mlp.register_forward_hook(lambda m, i, o: g.__setitem__("b", o.detach())),
               model.model.layers[K].register_forward_hook(lambda m, i, o: g.__setitem__("k", (o[0] if isinstance(o, tuple) else o).detach()))]
        try:
            for t in passages:
                ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
                model(ids)
                out["wA"].append(g["a"][0, 0, ch].item()); out["wB"].append(g["b"][0, 0, ch].item())
                for d in dims:
                    out["stream"][d].append(g["k"][0, :, d].clone())
        finally:
            for h in hs_: h.remove()
        return out

    PT = {"v": None, "d": 0}
    def _ph(m, i, o):
        if PT["v"] is not None:
            (o[0] if isinstance(o, tuple) else o)[0, 0, PT["d"]] = PT["v"][0].to((o[0] if isinstance(o, tuple) else o).dtype)
        return o
    @torch.no_grad()
    def patched(passages, vals, d):
        """Losses with channel d at the first token after layer K overwritten by vals."""
        model.eval(); rows = []
        h = model.model.layers[K].register_forward_hook(_ph)
        try:
            for t, v in zip(passages, vals):
                ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
                PT.update(v=v, d=d); n = ids.shape[1] - 1
                rows.append((model(ids, labels=ids).loss.item() * n, n))
        finally:
            PT["v"] = None; h.remove()
        return np.array(rows, dtype=np.float64)

    chan = {}
    streams = {}
    for cname, pz in (("nothing", []), (f"layer {A}", [top[A]]), (f"layer {Bq}", [top[Bq]]), ("both", [top[A], top[Bq]])):
        setw(pz, True)
        try:
            gq = grab(E_B, (ch, ctrl))
        finally:
            setw(pz, False)
        streams[cname] = gq["stream"]
        chan[cname] = {"wA": float(np.mean(gq["wA"])), "wB": float(np.mean(gq["wB"])), "after": float(np.mean([v[0].item() for v in gq["stream"][ch]]))}
        print(f"S3 zeroed {cname:9s}: layer {A} writes {chan[cname]['wA']:9.1f}  layer {Bq} writes {chan[cname]['wB']:9.1f}  channel {ch} after layer {K}: {chan[cname]['after']:9.1f}")
    sm["channel"] = {"A": A, "B": Bq, "ch": ch, "K": K, "values": chan}

    patch = {}
    def rec(nm, pl):
        d, lo, hi = boot_ci(pl, base2); patch[nm] = {"d": d, "lo": lo, "hi": hi}
        print(f"S4 {nm:52s} dloss {d:+.4f} [{lo:.4f},{hi:.4f}]")
    rec("clean model, patched with its own values", patched(E_B, streams["nothing"][ch], ch))
    setw([top[A], top[Bq]], True)
    try:
        rec("both zeroed, no patch", passage_losses(E_B))
        rec(f"both zeroed + clean channel {ch}, first token", patched(E_B, streams["nothing"][ch], ch))
        rec(f"both zeroed + clean channel {ctrl} (control)", patched(E_B, streams["nothing"][ctrl], ctrl))
    finally:
        setw([top[A], top[Bq]], False)
    rec(f"clean model + damaged channel {ch}, first token", patched(E_B, streams["both"][ch], ch))
    rec("clean model again, no patch (must be 0)", passage_losses(E_B))
    sm["patching"] = patch
    json.dump(sm, open(SM_PATH, "w"), indent=1)
    print("SECOND MODEL FINISHED |", SM_PATH)
except Exception:
    traceback.print_exc()
finally:
    model = None; gc.collect(); torch.cuda.empty_cache()
    model, tok, BASE = _small[0].to(DEV), _small[1], _small[2]
    print("0.5B model back on", DEV)
