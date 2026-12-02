# ===== Qwen2.5-1.5B: zero the layer-1 and layer-2 writers of the big first-token channel together =====
# No training. Parks the 0.5B model and puts it back at the end.
import numpy as np, traceback, gc, itertools
_small = (model.to("cpu"), tok, BASE)
try:
    model = None; gc.collect(); torch.cuda.empty_cache()
    name2 = "Qwen/Qwen2.5-1.5B"
    tok = AutoTokenizer.from_pretrained(name2)
    model = AutoModelForCausalLM.from_pretrained(name2, dtype=torch.float32).to(DEV)
    BASE = get_state()
    nL, H = len(model.model.layers), model.config.hidden_size
    base2 = passage_losses(E_B)
    AF_PATH = f"{OUT}/second_model_layers_1_2.json"
    af = {"model": name2, "baseline": mean_loss(base2)}
    print("loaded", name2, "| baseline wikitext", round(af["baseline"], 4))
    wname = lambda L: f"model.layers.{L}.mlp.down_proj.weight"
    out_of = lambda o: o[0] if isinstance(o, tuple) else o

    # 1. first-token residual stream after every layer, and every MLP's write, all channels
    @torch.no_grad()
    def trace(passages):
        model.eval(); g = {}
        hs_ = []
        for L in range(nL):
            hs_.append(model.model.layers[L].register_forward_hook(lambda m, i, o, L=L: g.__setitem__(("s", L), out_of(o)[0, 0].detach().float().cpu())))
            hs_.append(model.model.layers[L].mlp.register_forward_hook(lambda m, i, o, L=L: g.__setitem__(("m", L), o[0, 0].detach().float().cpu())))
        S = torch.zeros(nL, H); Mw = torch.zeros(nL, H)
        try:
            for t in passages:
                ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
                model(ids)
                for L in range(nL):
                    S[L] += g[("s", L)]; Mw[L] += g[("m", L)]
        finally:
            for h in hs_: h.remove()
        return S / len(passages), Mw / len(passages)
    S, Mw = trace(E_B)
    mid = nL // 2
    topch = torch.topk(S[mid].abs(), 3).indices.tolist()
    print("B1 largest first-token channels after layer", mid, ":", [(c, round(S[mid, c].item(), 1)) for c in topch])
    ch = topch[0]
    af["channel"] = ch
    af["stream"] = [S[L, ch].item() for L in range(nL)]; af["mlp_write"] = [Mw[L, ch].item() for L in range(nL)]
    order = sorted(range(nL), key=lambda L: -abs(Mw[L, ch].item()))
    A, Bq = (1, 2) if nL > 8 else (0, 1)   # the two early MLPs that write the channel
    print(f"B1 channel {ch}: layer {A} MLP writes {Mw[A, ch].item():.1f}, layer {Bq} MLP writes {Mw[Bq, ch].item():.1f}, stream after layer {Bq}: {S[Bq, ch].item():.1f}")

    # 2. inside those two layers: which weights of row `ch` carry the write? contribution = weight x input activation
    @torch.no_grad()
    def contributions(L, passages):
        model.eval(); g = {}
        h = model.model.layers[L].mlp.down_proj.register_forward_pre_hook(lambda m, inp: g.__setitem__("x", inp[0][0, 0].detach().float().cpu()))
        acc = None
        try:
            for t in passages:
                ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
                model(ids)
                acc = g["x"].clone() if acc is None else acc + g["x"]
        finally:
            h.remove()
        act = acc / len(passages)
        return act, BASE[wname(L)][ch].float() * act
    cands = {}
    for L in (A, Bq):
        act, contrib = contributions(L, E_B)
        idx = torch.topk(contrib.abs(), 5).indices.tolist()
        cands[L] = [(L, ch, j) for j in idx]
        wrank = {j: int((BASE[wname(L)].abs() > BASE[wname(L)][ch, j].abs()).sum().item()) + 1 for j in idx}
        for j in idx:
            print(f"B2 layer {L:2d} weight [{ch},{j}] = {BASE[wname(L)][ch, j].item():+.4f} (size rank {wrank[j]} in its matrix) x activation {act[j].item():+9.2f} = {contrib[j].item():+9.1f}  of {contrib.sum().item():.1f} total")
        af[f"cands_L{L}"] = [{"col": j, "w": BASE[wname(L)][ch, j].item(), "act": act[j].item(), "contrib": contrib[j].item(), "size_rank": wrank[j]} for j in idx]
    json.dump(af, open(AF_PATH, "w"), indent=1)

    # 3. zero them
    @torch.no_grad()
    def setw(pairs, zero):
        P = dict(model.named_parameters())
        for L, r, c in pairs:
            P[wname(L)][r, c] = 0.0 if zero else BASE[wname(L)][r, c].item()
    K = max(A, Bq)
    @torch.no_grad()
    def chan_after(passages, d):
        model.eval(); g = {}; vals = []
        h = model.model.layers[K].register_forward_hook(lambda m, i, o: g.__setitem__("k", out_of(o)[0, :, d].detach().clone()))
        try:
            for t in passages:
                ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
                model(ids); vals.append(g["k"])
        finally:
            h.remove()
        return vals
    @torch.no_grad()
    def writes(passages):
        model.eval(); g = {}; a = []; b = []
        hs_ = [model.model.layers[A].mlp.register_forward_hook(lambda m, i, o: g.__setitem__("a", o[0, 0, ch].item())),
               model.model.layers[Bq].mlp.register_forward_hook(lambda m, i, o: g.__setitem__("b", o[0, 0, ch].item()))]
        try:
            for t in passages:
                ids = tok(t, return_tensors="pt", truncation=True, max_length=512).input_ids.to(DEV)
                model(ids); a.append(g["a"]); b.append(g["b"])
        finally:
            for h in hs_: h.remove()
        return float(np.mean(a)), float(np.mean(b))
    res = {}
    def cost(nm, pairs):
        setw(pairs, True)
        try:
            d, lo, hi = boot_ci(passage_losses(E_B), base2)
            v = float(np.mean([x[0].item() for x in chan_after(E_B, ch)]))
            wa, wb = writes(E_B)
        finally:
            setw(pairs, False)
        res[nm] = {"d": d, "lo": lo, "hi": hi, "chan": v, "wA": wa, "wB": wb}
        print(f"B3 {nm:34s} dloss {d:+.4f} [{lo:.4f},{hi:.4f}] | L{A} writes {wa:8.1f} | L{Bq} writes {wb:8.1f} | channel after L{K}: {v:8.1f}")
        return d
    cost("nothing zeroed", [])
    tA, tB = cands[A][0], cands[Bq][0]
    dA = cost(f"top weight of layer {A} zeroed", [tA])
    dB = cost(f"top weight of layer {Bq} zeroed", [tB])
    dAB = cost("both top weights zeroed", [tA, tB])
    print(f"B3 sum of the two singles {dA + dB:+.4f} | both {dAB:+.4f} | ratio {dAB / (dA + dB) if abs(dA + dB) > 1e-6 else float('nan'):.2f}")
    d5A = cost(f"top 5 weights of layer {A} zeroed", cands[A])
    d5B = cost(f"top 5 weights of layer {Bq} zeroed", cands[Bq])
    d10 = cost("top 5 of both layers zeroed", cands[A] + cands[Bq])
    print(f"B3 top 5: sum of the two singles {d5A + d5B:+.4f} | both {d10:+.4f} | ratio {d10 / (d5A + d5B) if abs(d5A + d5B) > 1e-6 else float('nan'):.2f}")
    af["zeroing"] = res
    json.dump(af, open(AF_PATH, "w"), indent=1)

    # 4. patching the channel at the first token after layer K, for the most damaging set
    worst = cands[A] + cands[Bq] if d10 > dAB else [tA, tB]
    wl = "top 5 of both" if d10 > dAB else "both top weights"
    ctrl = (ch + 1) % H
    PT = {"v": None, "d": 0}
    def _ph(m, i, o):
        if PT["v"] is not None:
            out_of(o)[0, 0, PT["d"]] = PT["v"][0].to(out_of(o).dtype)
        return o
    @torch.no_grad()
    def patched(passages, vals, d):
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
    patch = {}
    def rec(nm, pl):
        d, lo, hi = boot_ci(pl, base2); patch[nm] = {"d": d, "lo": lo, "hi": hi}
        print(f"B4 {nm:56s} dloss {d:+.4f} [{lo:.4f},{hi:.4f}]")
    clean_ch, clean_ct = chan_after(E_B, ch), chan_after(E_B, ctrl)
    rec("clean model, patched with its own values (must be 0)", patched(E_B, clean_ch, ch))
    setw(worst, True)
    try:
        dam_ch = chan_after(E_B, ch)
        rec(f"{wl} zeroed, no patch", passage_losses(E_B))
        rec(f"{wl} zeroed + clean channel {ch}, first token", patched(E_B, clean_ch, ch))
        rec(f"{wl} zeroed + clean channel {ctrl} (control)", patched(E_B, clean_ct, ctrl))
    finally:
        setw(worst, False)
    rec(f"clean model + damaged channel {ch}, first token", patched(E_B, dam_ch, ch))
    rec("clean model again, no patch (must be 0)", passage_losses(E_B))
    af["patching"] = patch
    json.dump(af, open(AF_PATH, "w"), indent=1)
    print("LAYERS 1+2 FINISHED |", AF_PATH)
except Exception:
    traceback.print_exc()
finally:
    model = None; gc.collect(); torch.cuda.empty_cache()
    model, tok, BASE = _small[0].to(DEV), _small[1], _small[2]
    print("0.5B model back on", DEV)
